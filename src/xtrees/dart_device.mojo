# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DART's boosting round on the device (lane/apple-fast-dart, 2026-10-02).

FAST on every GPU vendor (Apple first, NVIDIA and AMD since lane cpu2-l5-trees)
and, since fam2-forests, IDENTICAL on every
vendor (`IDN_DART_DEVICE`); nothing here is
instantiated otherwise (`DART_DEVICE` guards every entry body and the
binding's registration), so IDENTICAL compiles main's code unchanged.

Main's `_DARTBase._boost_loop` (python/mojolearn/_expansion_trees.py) keeps
the running score on the host and, each round, walks every row through the
new tree on the host (`apply_trees`), takes the gradients on the host, sums
the leaf Newton statistics on the host, and runs `tree_score_add` once per
dropped tree to subtract it and once more to put it back rescaled: with
drop_rate 0.1 over 200 trees that is tens of host passes over a million
rows per round. Here one session (`x_trees_dart_open`) holds X, y, the
running score, the per-tree leaf index rows and the per-tree leaf values on
the device for the whole fit, and each round is

  step   drop draws (t threads, the counter RNG of xtrees/ops.mojo, the
         decision against host-prepared 53-bit integer thresholds, so the
         drop SET is main's bit for bit) and ONE row launch that gathers the
         dropped trees' leaf values through their leaf index rows, takes them
         off the score and writes the objective's gradient, hessian and fit
         target; the target and the flags come back once (the fit needs its
         labels) -- the only sync of the round;
  add    (per class tree) the leaf index row of the new tree (row walk), the
         leaf g/h sums (chunked, folded in a fixed order: no atomics), the
         Newton leaf values, and one row launch that adds the scaled new tree
         and the dropped trees' rescale (factor x the gathered sum) back
         onto the score; the leaf values go back to the host asynchronously
         for the model. A bagged fit (lane cpu2-l5-trees) passes the
         round's bag rows: the walk and the score update still cover every
         row, the leaf sums only the bag (in bag-list order). A
         column-sampled member arrives with its colid already remapped to
         X's columns (`x_trees_remap_cols`), so nothing here changes for it.

Deviations from main's spelling under this switch (FAST tier): the device
holds the score, gradients and leaf values in float32 (Metal has no
float64), the leaf sums fold per 8192-row chunk then across chunks instead
of one row-order chain, and the dropped trees come off and go back as one
gathered sum per row instead of one add per tree. The drop set, the shrink
factors and the tree shapes are main's."""
from max.gpu import block_idx, block_dim, grid_dim, thread_idx
from std.sys.compile import is_defined
from std.sys import has_accelerator
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.device_zero import enqueue_fill
from core.admitted_finite_status import enqueue_finite_word
from ensemble.nan_refusal import RF_NONFINITE_REFUSAL
from core.neural_context import process_ctx
from xtrees.ops import stream_base, draw
from xtrees.dart_units import (
    IDN_DART_DEVICE, DART_CHUNK, F32P, I32P, I64P, U16P, dart_init_unit, dart_drop_unit, dart_row_unit, dart_apply_unit,
    dart_leaf_sum_unit, dart_leaf_sum_rows_unit, dart_newton_unit, dart_add_unit, U64P, dart_predict_unit,
)
from std.memory import bitcast

# fam2-forests (2026-10-04), IDENTICAL, every vendor, default ON: the round
# below is DART's IDENTICAL route too (`IDN_DART_DEVICE`). Before, an
# IDENTICAL GPU fit ran main's `_boost_loop`: the score, every tree walk,
# the gradients, the leaf Newton sums and one score pass per dropped tree on
# the HOST each round. The kernel bodies now live in xtrees/dart_units.mojo
# with every float operation pinned under IDENTICAL (see that file), and the
# host column runs the same units (xtrees/dart_host.mojo), so NVIDIA, AMD,
# Apple and the host produce the same words. BITS CHANGE against the old
# IDENTICAL DART (float32 state and chunked leaf sums instead of float64
# row-order chains), on all four columns together.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path master switch; owner lane expdel2-37-series, EXP:2438 DELETED) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at ef6b727b53.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-46-trees.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_DART_DEVICE_OFF (old path; IDN_DART_DEVICE default kept, no A/B recorded for the old path) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at 4a48287b38.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_DART_DEVICE_OFF.patch; record in docs/TOMBSTONES.md.
# The gate itself is `xtrees/dart_units.mojo: IDN_DART_DEVICE` (shared with the host twin).

# FAST default since the M3 A/B (lane/apple-fast-dart 443f4b3cc,
# istella, n=1): dart 45,837 -> 24,730 ms (-46%), acc .9487 -> .9486;
# dart-reg 45,445 -> 24,837 ms (-45%), r2 .5507 -> .5514.
# TOMBSTONE: MOJOLEARN_DART_DEVICE_OFF (old path; DART_DEVICE FAST default kept, EXP:104 KEPT 741a5495d on M3 only; NVIDIA/AMD FAST A/B owed) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at 9a82517370.
# Restore: git apply experiments/removed/MOJOLEARN_DART_DEVICE_OFF.patch; record in docs/TOMBSTONES.md.
# lane cpu2-l5-trees (2026-10-04): FAST on EVERY GPU vendor, not Apple only.
# Before, a FAST NVIDIA or AMD fit ran main's `_boost_loop`, the score, the
# tree walks, the gradients, the leaf sums and the per-dropped-tree passes
# as host ops each round; the round here is the FAST + Apple round
# unchanged (float32 score, chunked leaf sums), now on every vendor.
comptime DART_DEVICE = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST and has_accelerator()
) or IDN_DART_DEVICE

# TOMBSTONE: MOJOLEARN_AFT_P11 (never-run Apple FAST programme card; restored 2026-11-15 as a paused programme, `fast` active again) deleted again 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFT_P11.purge-trees.patch
# TOMBSTONE: MOJOLEARN_AFT_P12 (never-run Apple FAST programme card; restored 2026-11-15 as a paused programme, `fast` active again) deleted again 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFT_P12.purge-trees.patch
from xtrees.dart_handles import DartHandles
# lane fast-3-trees: DART's leaf sums on `fast` NVIDIA/AMD (fast-only file; False in identical and on Apple)
from xtrees.fast_pass_switches import FAST_DART_LEAF_ATOMIC
# `dart_leaf_sums_fast` (xtrees/dart_leaf_sum_fast.mojo, fast-only) is NOT imported at module scope: its import is
# function-local, inside `comptime if FAST_DART_LEAF_ATOMIC` in `_dart_leaf_sums_fast_arm` below.
from core.fold_x_device import fold_x_fill, fold_x_store_into
from core.fold_x_wide import fold_x_wide_store
from xtrees.dart_abi import XD_ANSWER_RAW, XD_ANSWER_VALUES, XD_ANSWER_PROBA, XD_ANSWER_CODES
# the glue steps' kernels, launched over a slot answer's device buffers (`_answer_in_slot`)
from xtrees.glue_device import positive_codes_kernel
from xtrees.ops_device import transpose_f64_kernel
from xtrees.ops_device_elem import argmax_rows_kernel, softmax_rows_kernel

comptime TPB = 256
comptime GRID_MAX = 65535 * 16
comptime _DART_CTX = "MojolearnXTreesDartContextV3"


from core.launch_words import launch_tid as _tid


@always_inline
def _tstride() -> Int:
    return Int(grid_dim.x) * Int(block_dim.x)


def _blocks(units: Int) -> Int:
    return min((units + TPB - 1) // TPB, GRID_MAX)


# ------------------------------------------------------------------ kernels
# Each kernel is a grid-stride loop over its units; the unit bodies are
# xtrees/dart_units.mojo's (shared with the host column).
def dart_init_kernel(units: Int64, n: Int64, inits: F32P, score: F32P):
    """score[c * n + i] = inits[c]."""
    var e = _tid()
    var stride = _tstride()
    while e < Int(units):
        dart_init_unit(e, Int(n), inits, score)
        e += stride


def dart_drop_kernel(units: Int64, seed: Int64, stream: Int64, skip_thr: Int64, thr: I64P, flags: I32P):
    """flags[i] = 1 when iteration i is dropped this round: draw 0 of the
    round's stream decides the skip (`unit(draw) < skip_drop` as the exact
    integer compare of the top 53 bits against ceil(skip_drop * 2^53)),
    draw 1 + i the tree (against thr[i] = ceil(rate_i * 2^53)). The same
    draws as `uniform(.., 1 + t, drop_seed, it)` on the host."""
    var base = stream_base(Int(seed), Int(stream))
    var skip = (draw(base, 0) >> 11) < UInt64(skip_thr)
    var e = _tid()
    var stride = _tstride()
    while e < Int(units):
        dart_drop_unit(e, base, skip, thr, flags)
        e += stride


def dart_row_kernel(
    units: Int64, n: Int64, k: Int32, t: Int32, kind: Int32, node_cap: Int32, flags: I32P, coef: F32P,
    nodes: U16P, values: F32P, y: F32P, score: F32P, dsum: F32P, target: F32P, h: F32P, cached: F32P,
):
    """Per row: dsum[c, i] = the dropped trees' coef x leaf value, taken off
    the score; then main's `gradients` (kind 0 L2, 1 logloss, 2 softmax,
    class-major) into target = -g and h."""
    var e = Int(block_idx.x) * TPB + Int(thread_idx.x)
    var stride = _tstride()
    while e < Int(units):
        dart_row_unit(
            e, Int(n), Int(k), Int(t), kind, Int(node_cap), flags, coef, nodes, values, y, score, dsum, target, h, cached,
        )
        e += stride


def dart_row_kernel_reference(
    units: Int64, n: Int64, k: Int32, t: Int32, kind: Int32, node_cap: Int32, flags: I32P, coef: F32P,
    nodes: U16P, values: F32P, y: F32P, score: F32P, dsum: F32P, target: F32P, h: F32P,
):
    """Incumbent launch, no candidate cache allocation or launch argument."""
    dart_row_kernel(units, n, k, t, kind, node_cap, flags, coef, nodes, values, y, score, dsum, target, h, values)


def dart_apply_kernel(
    units: Int64, d: Int32, count: Int32, colid: I32P, quesval: F32P, left: I32P, x: F32P, row_off: Int64,
    nodes: U16P, bad: I32P,
):
    """nodes[row_off + i] = the leaf node row i reaches (main's `apply_trees`
    walk: left child l, right l + 1, leaf where left is -1). A walk that
    leaves the tree sets bad[0] and lands on node 0; the host raises."""
    var e = _tid()
    var stride = _tstride()
    while e < Int(units):
        dart_apply_unit(e, Int(d), Int(count), colid, quesval, left, x, Int(row_off), nodes, bad)
        e += stride


def dart_leaf_sum_kernel(
    units: Int64, n: Int64, n_nodes: Int32, row_off: Int64, class_off: Int64, nodes: U16P, target: F32P, h: F32P,
    part: F32P,
):
    """part[(q * n_nodes + k) * 2 + {0, 1}] = sum of g (= -target) and h over
    the rows of chunk q that reached node k, in row order."""
    var e = _tid()
    var stride = _tstride()
    while e < Int(units):
        dart_leaf_sum_unit(e, Int(n), Int(n_nodes), Int(row_off), Int(class_off), nodes, target, h, part)
        e += stride


def dart_leaf_sum_rows_kernel(
    units: Int64, n: Int64, m: Int64, n_nodes: Int32, row_off: Int64, class_off: Int64, rows: I32P, nodes: U16P,
    target: F32P, h: F32P, part: F32P, bad: I32P,
):
    """The bagged leaf sums: chunk q of the bag list rows[0 .. m), in list
    order (`dart_leaf_sum_rows_unit`)."""
    var e = _tid()
    var stride = _tstride()
    while e < Int(units):
        dart_leaf_sum_rows_unit(
            e, Int(n), Int(m), Int(n_nodes), Int(row_off), Int(class_off), rows, nodes, target, h, part, bad,
        )
        e += stride


def dart_newton_kernel(
    units: Int64, n_nodes: Int32, n_chunks: Int32, part: F32P, lam: Float32, l1: Float32, mds: Float32,
    voff: Int64, values: F32P,
):
    """values[voff + k] = main's `_newton_values` of the chunk sums folded
    in chunk order: -ThresholdL1(sum g, l1) / (sum h + lambda), clipped to
    +-max_delta_step when that is > 0, 0 where the denominator is not
    positive."""
    var e = _tid()
    var stride = _tstride()
    while e < Int(units):
        dart_newton_unit(e, Int(n_nodes), Int(n_chunks), part, lam, l1, mds, Int(voff), values)
        e += stride


def dart_add_kernel(
    units: Int64, class_off: Int64, row_off: Int64, voff: Int64, factor: Float32, shrink: Float32, nodes: U16P,
    values: F32P, dsum: F32P, score: F32P, cached: F32P,
):
    """score[c, i] += factor * dsum[c, i] + shrink * values[leaf of row i]:
    the dropped trees back at their rescaled weight (main: each one added
    again at coef x factor) and the new tree at its shrinkage."""
    var e = Int(block_idx.x) * TPB + Int(thread_idx.x)
    var stride = _tstride()
    while e < Int(units):
        dart_add_unit(e, Int(class_off), Int(row_off), Int(voff), factor, shrink, nodes, values, dsum, score, cached)
        e += stride


def dart_add_kernel_reference(
    units: Int64, class_off: Int64, row_off: Int64, voff: Int64, factor: Float32, shrink: Float32, nodes: U16P,
    values: F32P, dsum: F32P, score: F32P,
):
    """Incumbent launch, no candidate cache allocation or launch argument."""
    dart_add_kernel(units, class_off, row_off, voff, factor, shrink, nodes, values, dsum, score, values)


def dart_predict_kernel(
    units: Int64, n: Int64, d: Int32, k: Int32, nt: Int32, toff: I32P, colid: I32P, quesval: F32P, left: I32P,
    values: F32P, coef: U64P, inits: U64P, x: F32P, dst: U64P, bad: I32P,
):
    """dst[c * n + i] = DART's float64 raw score of row i for class c
    (`dart_predict_unit`): one unit per (class, row), its trees ascending."""
    var e = Int(block_idx.x) * TPB + Int(thread_idx.x)
    var stride = _tstride()
    while e < Int(units):
        dart_predict_unit(
            e, Int(n), Int(d), Int(k), Int(nt), toff, colid, quesval, left, values, coef, inits, x, dst, bad,
        )
        e += stride


# ------------------------------------------------------------------ session
struct DartSession(Movable):
    var n: Int
    var d: Int
    var k: Int
    var kind: Int
    var cap_iters: Int
    var node_cap: Int
    var n_chunks: Int
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var score: DeviceBuffer[DType.float32]
    var dsum: DeviceBuffer[DType.float32]
    var target: DeviceBuffer[DType.float32]
    var h: DeviceBuffer[DType.float32]
    var nodes: DeviceBuffer[DType.uint16]
    var values: DeviceBuffer[DType.float32]
    var cached: DeviceBuffer[DType.float32]
    var coef: DeviceBuffer[DType.float32]
    var thr: DeviceBuffer[DType.int64]
    var flags: DeviceBuffer[DType.int32]
    var bad: DeviceBuffer[DType.int32]
    var part: DeviceBuffer[DType.float32]
    var colid: DeviceBuffer[DType.int32]
    var quesval: DeviceBuffer[DType.float32]
    var left: DeviceBuffer[DType.int32]
    var rows: DeviceBuffer[DType.int32]

    def __init__(
        out self, n: Int, d: Int, k: Int, kind: Int, cap_iters: Int, node_cap: Int, n_chunks: Int,
        var x: DeviceBuffer[DType.float32], var y: DeviceBuffer[DType.float32],
        var score: DeviceBuffer[DType.float32], var dsum: DeviceBuffer[DType.float32],
        var target: DeviceBuffer[DType.float32], var h: DeviceBuffer[DType.float32],
        var nodes: DeviceBuffer[DType.uint16], var values: DeviceBuffer[DType.float32],
        var cached: DeviceBuffer[DType.float32],
        var coef: DeviceBuffer[DType.float32], var thr: DeviceBuffer[DType.int64],
        var flags: DeviceBuffer[DType.int32], var bad: DeviceBuffer[DType.int32],
        var part: DeviceBuffer[DType.float32], var colid: DeviceBuffer[DType.int32],
        var quesval: DeviceBuffer[DType.float32], var left: DeviceBuffer[DType.int32],
        var rows: DeviceBuffer[DType.int32],
    ):
        self.n = n
        self.d = d
        self.k = k
        self.kind = kind
        self.cap_iters = cap_iters
        self.node_cap = node_cap
        self.n_chunks = n_chunks
        self.x = x^
        self.y = y^
        self.score = score^
        self.dsum = dsum^
        self.target = target^
        self.h = h^
        self.nodes = nodes^
        self.values = values^
        self.cached = cached^
        self.coef = coef^
        self.thr = thr^
        self.flags = flags^
        self.bad = bad^
        self.part = part^
        self.colid = colid^
        self.quesval = quesval^
        self.left = left^
        self.rows = rows^


#: The open DART sessions (xtrees/dart_handles.mojo: the table read through
#: its pointer after the lock, the id minted with the keep; lane
#: gd-dart-threads, 2026-11-25. V2 was `DartRegistry`, whose methods read
#: `next_id` and the list through `self`, possibly before the lock).
comptime DART_SESSIONS = DartHandles[
    DartSession, "MojolearnXTreesDartSessionsV3", 3, "x_trees dart: unknown or closed session handle"
]


@always_inline
def _f(b: DeviceBuffer[DType.float32]) -> F32P:
    return b.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _i(b: DeviceBuffer[DType.int32]) -> I32P:
    return b.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _i64(b: DeviceBuffer[DType.int64]) -> I64P:
    return b.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _u16(b: DeviceBuffer[DType.uint16]) -> U16P:
    return b.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _dart_leaf_sums_fast_arm(
    ctx: DeviceContext, part: F32P, n: Int, m: Int, n_nodes: Int, n_chunks: Int,
    row_off: Int64, class_off: Int64, rows: I32P, nodes: U16P, target: F32P, h: F32P, bad: I32P,
) raises:
    """`dart_leaf_sums_fast` with the same arguments, named only inside the fast branch: the import is
    function-local so that no identical build reads xtrees/dart_leaf_sum_fast.mojo. Nothing is compiled
    here without FAST_DART_LEAF_ATOMIC; `dart_add` calls it only under that same condition."""
    comptime if FAST_DART_LEAF_ATOMIC:
        from xtrees.dart_leaf_sum_fast import dart_leaf_sums_fast
        dart_leaf_sums_fast(
            ctx, part, n, m, n_nodes, n_chunks, row_off, class_off, rows, nodes, target, h, bad,
        )


def dart_open(
    x_addr: Int, y_addr: Int, inits_addr: Int, n: Int, d: Int, k: Int, kind: Int, cap_iters: Int, node_cap: Int,
) raises -> Int:
    """Stage X (float32, row-major n x d), y (float32 n) and the k class
    starts on the device; allocate the score (k x n), the per-tree leaf
    index rows (cap_iters x k rows of n) and leaf values (node_cap each).
    Returns the handle."""
    comptime if DART_DEVICE:
        if n <= 0 or d <= 0 or k <= 0 or cap_iters <= 0 or node_cap <= 0 or node_cap > 65535:
            raise Error("x_trees dart_open: needs rows, features, classes, iterations and 1 <= node_cap <= 65535")
        var n_trees = cap_iters * k
        var n_chunks = (n + DART_CHUNK - 1) // DART_CHUNK
        var ctx = process_ctx[_DART_CTX]()
        var x = ctx.enqueue_create_buffer[DType.float32](n * d)
        # THE FOLD X WORD (lane vdf-scope-trees4, core/fold_x_device.mojo): a
        # member's fold slot (negative `x_addr`) is copied device to device;
        # a host address is the old upload. The same words either way.
        fold_x_fill(ctx, x, x_addr, n * d)
        var y = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_copy(dst_buf=y, src_ptr=F32P(unsafe_from_address=y_addr))
        var inits = ctx.enqueue_create_buffer[DType.float32](k)
        ctx.enqueue_copy(dst_buf=inits, src_ptr=F32P(unsafe_from_address=inits_addr))
        var score = ctx.enqueue_create_buffer[DType.float32](k * n)
        var dsum = ctx.enqueue_create_buffer[DType.float32](k * n)
        var target = ctx.enqueue_create_buffer[DType.float32](k * n)
        var h = ctx.enqueue_create_buffer[DType.float32](k * n)
        var nodes = ctx.enqueue_create_buffer[DType.uint16](n_trees * n)
        var values = ctx.enqueue_create_buffer[DType.float32](n_trees * node_cap)
        # Fit-owned exact cache, released by dart_close; no mutable-input reuse.
        var cached: DeviceBuffer[DType.float32]
        cached = values.copy()  # not read by B; no extra allocation
        var coef = ctx.enqueue_create_buffer[DType.float32](n_trees)
        var thr = ctx.enqueue_create_buffer[DType.int64](cap_iters)
        var flags = ctx.enqueue_create_buffer[DType.int32](cap_iters)
        var bad = ctx.enqueue_create_buffer[DType.int32](1)
        var part = ctx.enqueue_create_buffer[DType.float32](n_chunks * node_cap * 2)
        var colid = ctx.enqueue_create_buffer[DType.int32](node_cap)
        var quesval = ctx.enqueue_create_buffer[DType.float32](node_cap)
        var left = ctx.enqueue_create_buffer[DType.int32](node_cap)
        # the bag rows of the round (dart_add with m > 0), at most n
        var rows = ctx.enqueue_create_buffer[DType.int32](n)
        ctx.enqueue_function[dart_init_kernel](
            Int64(k * n), Int64(n), _f(inits), _f(score),
            grid_dim=(_blocks(k * n), 1, 1), block_dim=(TPB, 1, 1),
        )
        enqueue_fill[DType.int32](ctx, bad, Int32(0))
        # Lane a8c-device-x-linear-prep-rfe: X is tested on the device over
        # this upload (NaN or infinity, on bits), read back under the open's
        # one synchronize; the DART door's host scan of X before the round
        # (bindings/trees_public_boost_door.mojo, TREES_NONFINITE) is deleted.
        var x_status = ctx.enqueue_create_buffer[DType.int32](1)
        enqueue_finite_word(ctx, x.unsafe_ptr(), n * d, x_status, 0)
        var x_word = ctx.enqueue_create_host_buffer[DType.int32](1)
        ctx.enqueue_copy(dst_buf=x_word, src_buf=x_status)
        ctx.synchronize()
        _ = inits^
        if x_word.unsafe_ptr().unsafe_load(0) != Int32(0):
            raise Error("x_trees dart_open: " + RF_NONFINITE_REFUSAL)
        _ = x_status^
        _ = x_word^
        return DART_SESSIONS.add(DartSession(
            n, d, k, kind, cap_iters, node_cap, n_chunks, x^, y^, score^, dsum^, target^, h^, nodes^, values^, cached^,
            coef^, thr^, flags^, bad^, part^, colid^, quesval^, left^, rows^,
        ))
    else:
        raise Error("x_trees dart_open: built without DART_DEVICE (no accelerator)")


def dart_step(
    id: Int, coef_addr: Int, thr_addr: Int, flags_out: Int, bad_out: Int, targets: List[Int], t: Int, seed: Int,
    stream: Int, skip_thr: Int,
) raises:
    """One round's first half: the drop flags of iterations 0 .. t (draws on
    the device, coef[t * k] and thr[t] from the host), the dropped trees off
    the score, the gradients. Leaves the fit target of each class in the
    session's `target` plane (read there by the member fits,
    `rf_regressor_fit_dart_export`), writes the flags (int32 t) and the bad
    word (int32 1), then waits: the round's one sync."""
    comptime if DART_DEVICE:
        var sess = DART_SESSIONS.lease(id)
        var n = sess[].n
        var k = sess[].k
        # cpu4-forest: the member fits read the `target` plane on the
        # device (`rf_regressor_fit_dart_export`); no target crosses to the
        # host, so `targets` must be empty (kept in the signature only)
        if t < 0 or t > sess[].cap_iters or len(targets) != 0:
            raise Error("x_trees dart_step: iteration count or targets out of range")
        var ctx = process_ctx[_DART_CTX]()
        if t > 0:
            var csub = sess[].coef.create_sub_buffer[DType.float32](0, t * k)
            ctx.enqueue_copy(dst_buf=csub, src_ptr=F32P(unsafe_from_address=coef_addr))
            var tsub = sess[].thr.create_sub_buffer[DType.int64](0, t)
            ctx.enqueue_copy(dst_buf=tsub, src_ptr=I64P(unsafe_from_address=thr_addr))
            ctx.enqueue_function[dart_drop_kernel](
                Int64(t), Int64(seed), Int64(stream), Int64(skip_thr), _i64(sess[].thr),
                _i(sess[].flags),
                grid_dim=(_blocks(t), 1, 1), block_dim=(TPB, 1, 1),
            )
        ctx.enqueue_function[dart_row_kernel_reference](
            Int64(n), Int64(n), Int32(k), Int32(t), Int32(sess[].kind),
            Int32(sess[].node_cap), _i(sess[].flags), _f(sess[].coef),
            _u16(sess[].nodes), _f(sess[].values), _f(sess[].y),
            _f(sess[].score), _f(sess[].dsum), _f(sess[].target),
            _f(sess[].h),
            grid_dim=(_blocks(n), 1, 1), block_dim=(TPB, 1, 1),
        )
        if t > 0:
            var fsub = sess[].flags.create_sub_buffer[DType.int32](0, t)
            ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=flags_out), src_buf=fsub)
        ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=bad_out), src_buf=sess[].bad)
        ctx.synchronize()
    else:
        raise Error("x_trees dart_step: built without DART_DEVICE (no accelerator)")


def dart_add(
    id: Int, colid_addr: Int, quesval_addr: Int, left_addr: Int, values_out: Int, j: Int, c: Int, lo: Int,
    n_nodes: Int, shrink: Float64, factor: Float64, lam: Float64, l1: Float64, mds: Float64, rows_addr: Int, m: Int,
) raises:
    """One round's second half for class c's new tree j (its nodes lo ..
    lo + n_nodes of the forest arrays, colid already in X's columns): the
    leaf index row of EVERY row, the Newton leaf values (to values_out,
    float32 n_nodes, landed by the next sync) and the score update of every
    row. No wait.

    m > 0 (lane cpu2-l5-trees, a bagged fit): rows_addr holds the round's
    bag rows (int32 m, ascending, the `x_trees_bag_rows` list) and the leaf
    sums take those rows only, chunked over the list positions in list
    order (`dart_leaf_sum_rows_unit`); m == 0: every row, as before. The
    caller keeps the bag list alive until the next `dart_step` (the copy
    lands by that sync)."""
    comptime if DART_DEVICE:
        var sess = DART_SESSIONS.lease(id)
        var n = sess[].n
        var k = sess[].k
        var node_cap = sess[].node_cap
        var n_chunks = sess[].n_chunks
        if j < 0 or j >= sess[].cap_iters * k or c < 0 or c >= k:
            raise Error("x_trees dart_add: tree or class index out of range")
        if n_nodes < 1 or n_nodes > node_cap or lo < 0:
            raise Error("x_trees dart_add: a tree with more nodes than 2 * num_leaves - 1")
        if m < 0 or m > n:
            raise Error("x_trees dart_add: bag row count out of range")
        var ctx = process_ctx[_DART_CTX]()
        var csub = sess[].colid.create_sub_buffer[DType.int32](0, n_nodes)
        ctx.enqueue_copy(dst_buf=csub, src_ptr=I32P(unsafe_from_address=colid_addr + 4 * lo))
        var qsub = sess[].quesval.create_sub_buffer[DType.float32](0, n_nodes)
        ctx.enqueue_copy(dst_buf=qsub, src_ptr=F32P(unsafe_from_address=quesval_addr + 4 * lo))
        var lsub = sess[].left.create_sub_buffer[DType.int32](0, n_nodes)
        ctx.enqueue_copy(dst_buf=lsub, src_ptr=I32P(unsafe_from_address=left_addr + 4 * lo))
        var row_off = Int64(j * n)
        var class_off = Int64(c * n)
        var voff = Int64(j * node_cap)
        ctx.enqueue_function[dart_apply_kernel](
            Int64(n), Int32(sess[].d), Int32(n_nodes), _i(sess[].colid),
            _f(sess[].quesval), _i(sess[].left), _f(sess[].x), row_off,
            _u16(sess[].nodes), _i(sess[].bad),
            grid_dim=(_blocks(n), 1, 1), block_dim=(TPB, 1, 1),
        )
        comptime if FAST_DART_LEAF_ATOMIC:
            # fast NVIDIA/AMD (dart_leaf_sum_fast.mojo): one pass over the rows / bag list, atomics per cell.
            # lane tier-sep-trees (2026-12-02): the bag-row copy is repeated here so the identical branch below
            # is the pre-fast block verbatim (one indent level), not a restructured copy of it.
            if m > 0:
                n_chunks = (m + DART_CHUNK - 1) // DART_CHUNK
                var rsub = sess[].rows.create_sub_buffer[DType.int32](0, m)
                ctx.enqueue_copy(dst_buf=rsub, src_ptr=I32P(unsafe_from_address=rows_addr))
            _dart_leaf_sums_fast_arm(
                ctx, _f(sess[].part), n, m, n_nodes, n_chunks, row_off, class_off, _i(sess[].rows),
                _u16(sess[].nodes), _f(sess[].target), _f(sess[].h), _i(sess[].bad),
            )
        else:
            if m > 0:
                n_chunks = (m + DART_CHUNK - 1) // DART_CHUNK
                var rsub = sess[].rows.create_sub_buffer[DType.int32](0, m)
                ctx.enqueue_copy(dst_buf=rsub, src_ptr=I32P(unsafe_from_address=rows_addr))
                var units = n_nodes * n_chunks
                ctx.enqueue_function[dart_leaf_sum_rows_kernel](
                    Int64(units), Int64(n), Int64(m), Int32(n_nodes), row_off, class_off, _i(sess[].rows),
                    _u16(sess[].nodes), _f(sess[].target), _f(sess[].h),
                    _f(sess[].part), _i(sess[].bad),
                    grid_dim=(_blocks(units), 1, 1), block_dim=(TPB, 1, 1),
                )
            else:
                var units = n_nodes * n_chunks
                ctx.enqueue_function[dart_leaf_sum_kernel](
                    Int64(units), Int64(n), Int32(n_nodes), row_off, class_off, _u16(sess[].nodes),
                    _f(sess[].target), _f(sess[].h), _f(sess[].part),
                    grid_dim=(_blocks(units), 1, 1), block_dim=(TPB, 1, 1),
                )
        ctx.enqueue_function[dart_newton_kernel](
            Int64(n_nodes), Int32(n_nodes), Int32(n_chunks), _f(sess[].part), Float32(lam),
            Float32(l1), Float32(mds), voff, _f(sess[].values),
            grid_dim=(_blocks(n_nodes), 1, 1), block_dim=(TPB, 1, 1),
        )
        ctx.enqueue_function[dart_add_kernel_reference](
            Int64(n), class_off, row_off, voff, Float32(factor), Float32(shrink), _u16(sess[].nodes),
            _f(sess[].values), _f(sess[].dsum), _f(sess[].score),
            grid_dim=(_blocks(n), 1, 1), block_dim=(TPB, 1, 1),
        )
        var vsub = sess[].values.create_sub_buffer[DType.float32](j * node_cap, n_nodes)
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=values_out), src_buf=vsub)
    else:
        raise Error("x_trees dart_add: built without DART_DEVICE (no accelerator)")


def dart_close(id: Int, bad_out: Int) raises:
    """Wait for every queued launch and copy (the last tree's leaf values),
    write the bad word, and free the session."""
    comptime if DART_DEVICE:
        var sess = DART_SESSIONS.lease(id)
        var ctx = process_ctx[_DART_CTX]()
        ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=bad_out), src_buf=sess[].bad)
        ctx.synchronize()
        var gone = DART_SESSIONS.retire(id)
        _ = gone^
        _ = sess^
    else:
        raise Error("x_trees dart_close: built without DART_DEVICE (no accelerator)")


@always_inline
def _u64(b: DeviceBuffer[DType.uint64]) -> U64P:
    return b.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


struct DartForest(Movable):
    """A fitted DART forest on the device (N039 / N041, lane ne1-a-trees,
    2026-11-06): the T + 1 node offsets, the T coefficient and k class-start
    float64 words and the four concatenated per-node arrays, exactly the
    buffers `dart_predict` filled per call, uploaded once per fitted model
    and kept under a handle the tree door's resident table holds."""
    var nt: Int
    var d: Int
    var k: Int
    var total: Int
    var toff: DeviceBuffer[DType.int32]
    var coef: DeviceBuffer[DType.uint64]
    var inits: DeviceBuffer[DType.uint64]
    var colid: DeviceBuffer[DType.int32]
    var quesval: DeviceBuffer[DType.float32]
    var left: DeviceBuffer[DType.int32]
    var values: DeviceBuffer[DType.float32]

    def __init__(
        out self, nt: Int, d: Int, k: Int, total: Int,
        var toff: DeviceBuffer[DType.int32], var coef: DeviceBuffer[DType.uint64],
        var inits: DeviceBuffer[DType.uint64], var colid: DeviceBuffer[DType.int32],
        var quesval: DeviceBuffer[DType.float32], var left: DeviceBuffer[DType.int32],
        var values: DeviceBuffer[DType.float32],
    ):
        self.nt = nt
        self.d = d
        self.k = k
        self.total = total
        self.toff = toff^
        self.coef = coef^
        self.inits = inits^
        self.colid = colid^
        self.quesval = quesval^
        self.left = left^
        self.values = values^

    def bytes(self) -> Int:
        return 4 * (self.nt + 1) + 8 * self.nt + 8 * self.k + 16 * self.total


#: The kept DART forests (xtrees/dart_handles.mojo, as `DART_SESSIONS`; V3
#: was `DartForests`, the same `self` reads before the lock).
comptime DART_FORESTS = DartHandles[
    DartForest, "MojolearnXTreesDartForestsV4", 4, "x_trees dart: unknown or released forest handle"
]


def dart_forest_prepare(
    colids: List[Int], quesvals: List[Int], lefts: List[Int], leaf_values: List[Int], sizes: List[Int],
    coefs: List[Float64], inits: List[Float64], d: Int, k: Int,
) raises -> Int:
    """Upload one fitted DART forest (the per-tree host arrays of
    `dart_predict`) once; returns its handle. The copies land before this
    returns (one sync), so the host arrays may change afterwards."""
    var nt = len(sizes)
    if (
        d <= 0 or k <= 0 or nt < 1 or len(colids) != nt or len(quesvals) != nt or len(lefts) != nt
        or len(leaf_values) != nt or len(coefs) != nt or len(inits) != k
    ):
        raise Error("x_trees dart_predict: needs features, classes, trees and one address per tree and class")
    # glue: the T + 1 node offsets and the T + k float64 words (model metadata, T-sized)
    var toff = List[Int32](length=nt + 1, fill=0)
    var total = 0
    for j in range(nt):  # small-loop(nt: per-tree node offsets): T + 1 model offsets, metadata not data
        if sizes[j] < 1:
            raise Error("x_trees dart_predict: empty tree")
        total += sizes[j]
        if total >= (1 << 31):
            raise Error("x_trees dart_predict: more than 2^31 forest nodes")
        toff[j + 1] = Int32(total)
    # the T coefficient and k class-start float64 words cross as their bit
    # patterns, one bulk copy each (no host pass over them)
    var cw = coefs.copy()
    var iw = inits.copy()
    var ctx = process_ctx[_DART_CTX]()
    var toff_d = ctx.enqueue_create_buffer[DType.int32](nt + 1)
    ctx.enqueue_copy(dst_buf=toff_d, src_ptr=toff.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]())
    var coef_d = ctx.enqueue_create_buffer[DType.uint64](nt)
    ctx.enqueue_copy(dst_buf=coef_d, src_ptr=cw.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[UInt64]())
    var inits_d = ctx.enqueue_create_buffer[DType.uint64](k)
    ctx.enqueue_copy(dst_buf=inits_d, src_ptr=iw.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[UInt64]())
    var colid = ctx.enqueue_create_buffer[DType.int32](total)
    var quesval = ctx.enqueue_create_buffer[DType.float32](total)
    var left = ctx.enqueue_create_buffer[DType.int32](total)
    var values = ctx.enqueue_create_buffer[DType.float32](total)
    for j in range(nt):  # glue: one copy per tree and array (the model upload)
        var lo = Int(toff[j])
        var cnt = sizes[j]
        var csub = colid.create_sub_buffer[DType.int32](lo, cnt)
        ctx.enqueue_copy(dst_buf=csub, src_ptr=I32P(unsafe_from_address=colids[j]))
        var qsub = quesval.create_sub_buffer[DType.float32](lo, cnt)
        ctx.enqueue_copy(dst_buf=qsub, src_ptr=F32P(unsafe_from_address=quesvals[j]))
        var lsub = left.create_sub_buffer[DType.int32](lo, cnt)
        ctx.enqueue_copy(dst_buf=lsub, src_ptr=I32P(unsafe_from_address=lefts[j]))
        var vsub = values.create_sub_buffer[DType.float32](lo, cnt)
        ctx.enqueue_copy(dst_buf=vsub, src_ptr=F32P(unsafe_from_address=leaf_values[j]))
    ctx.synchronize()
    # the staged host lists live until the copies above landed
    _ = toff^
    _ = cw^
    _ = iw^
    return DART_FORESTS.add(DartForest(nt, d, k, total, toff_d^, coef_d^, inits_d^, colid^, quesval^, left^, values^))


def dart_forest_bytes(id: Int) raises -> Int:
    """The device bytes a kept forest holds (the door's resident cap)."""
    var kept = DART_FORESTS.lease(id)
    return kept[].bytes()


def _answer_in_slot(ctx: DeviceContext, raw: DeviceBuffer[DType.uint64], word: Int, n: Int, k: Int,
                    answer: Int) raises:
    """THE DEVICE HAND-OFF's dst (lane w1041; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT): the k x n class-major
    float64 scores `raw` as XD_ANSWER_* in the slot the negative `word` names, by the kernels the glue steps of the host
    form launch (gbdt/dart_member.mojo `_codes`, `_decision`: transpose, softmax, argmax, positive codes), over device
    buffers: none of those steps' words comes home. Waits."""
    if answer == XD_ANSWER_CODES and k == 1:
        var signs = ctx.enqueue_create_buffer[DType.int32](n)
        ctx.enqueue_function[positive_codes_kernel](
            _u64(raw), Int64(n), _i(signs), grid_dim=(_blocks(n), 1, 1), block_dim=(TPB, 1, 1))
        fold_x_store_into(ctx, word, signs.create_sub_buffer[DType.float32](0, n), n)
        _ = signs^
        return
    if answer == XD_ANSWER_VALUES and k == 1:
        fold_x_wide_store(ctx, raw, word, n)
        return
    var columns = 2 if k == 1 else k
    # the class columns one after another (k == 1: a column of zeros, then the score), then row-major
    var planes = ctx.enqueue_create_buffer[DType.uint64](columns * n)
    if k == 1:
        enqueue_fill[DType.uint64](ctx, planes, UInt64(0))
    ctx.enqueue_copy(dst_buf=planes.create_sub_buffer[DType.uint64]((columns - k) * n, k * n),
                     src_buf=raw.create_sub_buffer[DType.uint64](0, k * n))
    var rows = ctx.enqueue_create_buffer[DType.uint64](columns * n)
    ctx.enqueue_function[transpose_f64_kernel](
        _u64(rows), _u64(planes), Int64(columns), Int64(n), grid_dim=(_blocks(columns * n), 1, 1), block_dim=(TPB, 1, 1))
    if answer == XD_ANSWER_CODES:
        var codes = ctx.enqueue_create_buffer[DType.int32](n)
        ctx.enqueue_function[argmax_rows_kernel](
            _u64(rows), Int64(n), Int64(columns), _i(codes), grid_dim=(_blocks(n), 1, 1), block_dim=(TPB, 1, 1))
        fold_x_store_into(ctx, word, codes.create_sub_buffer[DType.float32](0, n), n)
        _ = codes^
    else:
        if answer == XD_ANSWER_PROBA:
            ctx.enqueue_function[softmax_rows_kernel](
                _u64(rows), Int64(n), Int64(columns), grid_dim=(_blocks(n), 1, 1), block_dim=(TPB, 1, 1))
        fold_x_wide_store(ctx, rows, word, columns * n)
    _ = rows^
    _ = planes^


def dart_forest_predict(id: Int, x_addr: Int, out_addr: Int, n: Int, d: Int, k: Int,
                        answer: Int = XD_ANSWER_RAW) raises:
    """DART's raw score over a kept forest: the launch `dart_predict` made,
    on the same buffers' bytes, with only X uploaded. X is float32 n x d
    row-major; writes the k x n class-major float64 raw score to out_addr,
    or, for another `answer` (XD_ANSWER_*), what the member makes of it into
    the slot the negative out_addr names (`_answer_in_slot`).
    Raises when a walk leaves its tree."""
    if (out_addr < 0) != (answer != XD_ANSWER_RAW):
        raise Error("x_trees dart_predict: raw scores go to a host address, every other answer to a slot")
    if n <= 0:
        return
    # held for this predict: a release on another thread frees the buffers
    # only after the launch below has finished and this copy is dropped
    var kept = DART_FORESTS.lease(id)
    if kept[].d != d or kept[].k != k:
        raise Error("x_trees dart_predict: the forest was prepared for another feature or class count")
    var nt = kept[].nt
    var ctx = process_ctx[_DART_CTX]()
    var x = ctx.enqueue_create_buffer[DType.float32](n * d)
    # THE FOLD X WORD (core/fold_x_device.mojo; lane vdf-scope-trees2b): a
    # negative `x_addr` names a fold slot a model-selection member took on the
    # device (row-major n x d): one device copy, the bytes the host upload of
    # the gathered rows writes; a host address is the old upload.
    fold_x_fill(ctx, x, x_addr, n * d)
    var out = ctx.enqueue_create_buffer[DType.uint64](k * n)
    var bad = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill[DType.int32](ctx, bad, Int32(0))
    ctx.enqueue_function[dart_predict_kernel](
        Int64(k * n), Int64(n), Int32(d), Int32(k), Int32(nt), _i(kept[].toff),
        _i(kept[].colid), _f(kept[].quesval), _i(kept[].left),
        _f(kept[].values), _u64(kept[].coef), _u64(kept[].inits),
        _f(x), _u64(out), _i(bad),
        grid_dim=(_blocks(k * n), 1, 1), block_dim=(TPB, 1, 1),
    )
    if answer == XD_ANSWER_RAW:
        ctx.enqueue_copy(dst_ptr=U64P(unsafe_from_address=out_addr), src_buf=out)
    var bad_h = List[Int32](length=1, fill=0)
    ctx.enqueue_copy(dst_ptr=bad_h.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](), src_buf=bad)
    if answer != XD_ANSWER_RAW:
        _answer_in_slot(ctx, out, out_addr, n, k, answer)
    ctx.synchronize()
    # the forest's buffers, and this call's three, stay held until the launch and the copies above have finished
    _ = kept[].nt
    _ = x^
    _ = out^
    _ = bad^
    if bad_h[0] != Int32(0):
        raise Error("x_trees dart_predict: a tree walk left its tree (child or column out of range)")


def dart_forest_release(id: Int) raises:
    # An unknown handle is already released. Queued launches on a kept
    # forest finished at their own sync (every predict synchronizes before
    # it returns, holding its own copy of the entry).
    try:
        var gone = DART_FORESTS.retire(id)
        _ = gone^
    except:
        pass


def dart_predict(
    x_addr: Int, colids: List[Int], quesvals: List[Int], lefts: List[Int], leaf_values: List[Int], sizes: List[Int],
    coefs: List[Float64], inits: List[Float64], out_addr: Int, n: Int, d: Int, k: Int,
    answer: Int = XD_ANSWER_RAW,
) raises:
    """DART's predict on the device (lane cpu2-l5-trees, `x_trees_dart_predict`;
    every GPU build, every mode). Replaces `_DARTBase._raw`'s per-tree
    `x_trees_apply` + host `x_trees_tree_score_add` loop.

    X is float32 n x d row-major; tree j (of T = len(sizes), class j % k)
    is the sizes[j] nodes at colids[j] / quesvals[j] / lefts[j] (int32 /
    float32 / int32, tree-relative children and X's columns) with float32
    leaf values at leaf_values[j] and the float64 coefficient coefs[j];
    inits holds the k float64 class starts. Writes the k x n class-major
    float64 raw score to out_addr (`dart_predict_unit`: trees ascending per
    row, soft binary64, the words of main's host adds under IDENTICAL).
    The one-call form of `dart_forest_prepare` + `dart_forest_predict` +
    `dart_forest_release` (the same buffers and launch; a kept forest skips
    the prepare on later calls). Raises when a walk leaves its tree."""
    if n <= 0:
        return
    var id = dart_forest_prepare(colids, quesvals, lefts, leaf_values, sizes, coefs, inits, d, k)
    try:
        dart_forest_predict(id, x_addr, out_addr, n, d, k, answer)
    finally:
        dart_forest_release(id)
