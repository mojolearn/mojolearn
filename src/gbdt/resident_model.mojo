# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device-resident parsed GBDT model (lane/gbdt-resident-predict,
2026-09-17, DEVIATION 2980).

`gbdt/estimator.mojo`'s header (policy choice 1) says the model crosses
the CPython boundary as its own text and that this costs a parse per
`predict` call; it names the fix, "a cached parse keyed on the text", and
asks that it be built when someone measures the cost. lane/infer-speed-
trees measured it: on an RTX 4090 the parse of a 1000-tree Logloss model
is 34 ms of a 100 ms `predict` over 1,000,000 taxi rows, and the rest of
that call is a `DeviceContext` per call, three host copies of the input
matrix, one pinned staging ring per feature and the pack and upload of
every tree's split records and leaf values.

This file is that cached parse. The FIRST `predict` or `predict_proba`
after a fit or a load hands the text to `gbdt_resident_prepare`, which
parses it once, packs the oblivious ensemble once, uploads the pack and
every feature's border list once, and keeps them in a process-wide
registry under an integer handle the Python instance holds
(`GradientBoosting._resident`). Every later call goes through
`gbdt_resident_predict` with the handle. The registry is
`core/forest_inference_model.mojo`'s FOREST-RESIDENT-1 shape and
`neighbors/resident_index.mojo`'s (DEVIATION 2921): one `_Global` per
numeric tier, monotonically increasing handles, the calling extension
holding the GIL across prepare, predict and release, and every buffer of
an entry destroyed before the context that created it (DEVIATION 1946).

WHAT DOES NOT CHANGE, AND WHY NO BIT CAN MOVE. The device work of a
resident call is the device work of `gbdt/train.mojo::predict_floats` and
`predict_multi_floats`, statement for statement:

  * the compressed index is built by the same `binarize_float_feature_kernel`
    launch per bordered feature, with the same `feature_offset`, mask, shift
    and border list, over the same float32 values after the same NaN
    substitution (`nan_substitution` per `nan_treatment`, the same refusal
    text for a NaN on an `AsIs` column); features without borders are
    skipped exactly as `_build_cindex_from_floats` skips them;
  * the cursor is filled with `Float32(model.bias)` and every oblivious
    tree is applied in tree order with the same grid. FAST
    use the same `compute_bins_and_add_kernel` launch per tree; IDENTICAL
    groups at most four consecutive trees while retaining the same ordered
    float32 additions and split walk
    (`gbdt/methods/doc_parallel_boosting.mojo::predict`); the split records
    and leaf values it reads are the bytes that function packs, packed once
    here instead of once per call. The one per-call word is
    `feature_offset * n_rows`, an integer product the pack multiplies in on
    the host exactly as `predict` does;
  * a non-symmetric ensemble (DEVIATION 259) is applied by that same
    `predict` function, called here with the resident compressed index, so
    its per-tree path is untouched and it still gains the cached parse;
  * the transforms are the same statements over the same readback:
    `multiclass_probabilities`'s loop body per row (the max seeded at zero
    for the pinned class, `identical_exp64`, one double division per
    class), `one_vs_all_probabilities`'s element, and for the Logloss and
    CrossEntropy pair `1 / (1 + identical_exp64(-r))` and `1 - p` in
    double, the two statements of `gbdt_sigmoid_pair` (DEVIATION 2902)
    over the exact widening of the float32 raw value; every one is per
    row, and the rows fan out to host threads.

What moves out of the call: the parse, the `DeviceContext`, the pack and
its six uploads, the border uploads, and the per-feature staging ring
with its drain per revolution. The input may arrive ROW-MAJOR (the C-order
float32 array a caller usually holds, DEVIATION 2637's shape for the
forests): the staging pass writes the column-major pinned buffer straight
from it, so the per-call native transpose the column-major contract cost
(`_buffer.as_f32_colmajor`, DEVIATION 2472) is gone. The staging pass and
the Logloss pair fan out to host threads (`MOJOLEARN_CPU_THREADS`, the
forests' `host_worker_count`); staging moves bytes and substitutes NaNs
and the pair is per row, so no bit depends on the thread count. What is retained across calls of the same
row count, exact size as FOREST-IO-REUSE-1 retains it: one pinned host
staging buffer for the input, the device input, the compressed index,
the cursor and the pinned readback; a call with a different row count
releases the set and allocates the new size. The whole input goes up in
ONE copy and the whole cursor comes back in one, and the call waits on
the stream ONCE, at the readback.

The old per-call entries (`gbdt_predict`, `gbdt_predict_multi`) stay for
older bindings and for the verifier; the Python layer takes this door
only where the loaded binding exports it.

NEGATIVE CONTROL. `-D MOJOLEARN_GBDT_RESIDENT_SABOTAGE=1` (default off)
adds 1.0 to row 0 of plane 0 of the readback before any transform, so a
build with it moves every infer and proba cell that goes through this
door and nothing that does not; the identity gate's sabotage column is
built with it.
"""
from std.memory import unsafe_memcpy
from std.sys.compile import is_defined

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE as _DEVCTX_MODE, NUMERIC_IDENTICAL as _DEVCTX_IDENTICAL

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo,
#: lane/devctx-lifetime): a context per call exhausts Metal command queues.
comptime _DEVCTX_SLOT = "MojolearnGbdtContextIdenticalV3" if _DEVCTX_MODE == _DEVCTX_IDENTICAL else "MojolearnGbdtContextFastV3"


from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    identical_exp64,
)
from core.device_zero import enqueue_fill
from gbdt.data.quantization import NAN_TREATMENT_AS_IS, nan_substitution
from gbdt.gpu_data.compressed_index_builder import (
    CompressedIndexLayout,
    build_layout,
)
from gbdt.gpu_data.kernel.binarize import (
    BINARIZE_BLOCK_SIZE,
    BINARIZE_DOCS_PER_THREAD,
    binarize_float_feature_kernel,
)
from gbdt.gb_oob_device import gb_oob_curve_device
from gbdt.methods.doc_parallel_boosting import (
    PREDICT_CAPTURE_CLASS_STAGES, PREDICT_CAPTURE_STAGED, model_approx_dim, predict, predict_capture, seed_cursor,
)
from gbdt.models.add_non_symmetric_tree_doc_parallel import (
    IDN_NS_RESIDENT_PACK,
    NsResidentPack,
    ns_resident_apply,
)
from gbdt.models.kernel.combination_code import (
    ResidentCombinationPlan,
    enqueue_combination_columns_resident,
)
from gbdt.models.kernel.resident_ctr import (
    ResidentCtrPlan,
    enqueue_resident_ctr_expand,
    resident_ctr_raise_if_bad,
)
from gbdt.models.tensor_ctr_apply import TTensorCtrApplyTable
from gbdt.apple_fast_classical import AFCL_PREDICT_BLOCK
from gbdt.models.kernel.add_bin_values import (
    compute_bins_and_add_four_kernel,
    compute_bins_and_add_kernel,
)
# lane fast-2-trees (2026-12-02): `fast` NVIDIA/AMD takes the four-tree resident apply (fast-only gate; False in identical)
from gbdt.fast_pass_switches import FAST_PREDICT_FOUR
from gbdt.models.model_text import load_model_text
from gbdt.models.oblivious_model import BIN_SPLIT_TAKE_BIN
from gbdt.train import TrainedModel, model_input_features
from gbdt.models.kernel.resident_link import (
    LINK_BLOCK,
    LINK_CLASS_BINARY,
    LINK_CLASS_CODES,
    LINK_CLASS_OVA,
    LINK_CLASS_PINNED,
    LINK_CLASS_SOFTMAX,
    LINK_EXP,
    LINK_LOG_PAIR,
    LINK_LOG_PAIR_TWICE,
    LINK_LOG_SIGMOID,
    LINK_LOG_SOFTMAX,
    LINK_RAW_TWICE,
    STAGE_BLOCK,
    STAGE_NO_BAD,
    STAGE_SKIP,
    LINK_LOG_PINNED,
    class_codes_link_kernel,
    class_softmax_link_kernel,
    class_value_link_kernel,
    exp_link_kernel,
    log_pair_link_kernel,
    log_pinned_link_kernel,
    log_sigmoid_link_kernel,
    resident_link_kernel,
    resident_stage_kernel,
    twice_link_kernel,
)
from core.shared_slot import SharedSlot
from core.fold_x_device import fold_x_fill, fold_x_store_into
from core.fold_x_wide import fold_x_wide_store


#: `gbdt_resident_predict`'s modes. The first three are
#: `gbdt/estimator.mojo`'s `PREDICT_RAW`, `PREDICT_SOFTMAX` and
#: `PREDICT_SIGMOID`, the same numbers; the fourth is the Logloss and
#: CrossEntropy `predict_proba` pair written as float64 `[1 - p, p]` per row
#: (`gbdt_sigmoid_pair`'s two statements, DEVIATION 2902), one-dimensional
#: models only.
comptime RESIDENT_RAW = 0
comptime RESIDENT_SOFTMAX = 1
comptime RESIDENT_SIGMOID = 2
comptime RESIDENT_SIGMOID_PAIR = 3
#: GradientBoostingClassifier's FAST binary codes: int64, from the unchanged raw cursor. (Modes 5 and 6, the FAST int64
#: codes of `GradientBoosting.predict_classes`, went with that method, lane w1057: LINK_CLASS_PINNED and LINK_CLASS_OVA
#: answer predict's class in either mode.)
comptime RESIDENT_CLASSES_BINARY = 4

#: One float32 slab per model column holds `[count, border_0, ...]`, the
#: layout `_build_cindex_from_floats` stages per feature into a 256-float
#: buffer; the kernel reads the count from slot 0.
comptime BORDER_SLAB = 256

comptime RESIDENT_SABOTAGE = is_defined["MOJOLEARN_GBDT_RESIDENT_SABOTAGE"]()

#: The identity gate's control for `gbdt_sigmoid_pair`, honored on the
#: resident pair path too so that column keeps its reach over the GPU
#: proba cells (`bindings/_mojolearn_gbdt.mojo::GBDT_PAIR_SABOTAGE`).
comptime PAIR_SABOTAGE = is_defined["MOJOLEARN_FOREST_HOST_SABOTAGE"]()


# TOMBSTONE: MOJOLEARN_GBDT_PREDICT_PACKED (DELETE-EXPERIMENT, EXP:171 NEUTRAL, held only for a never-run Apple FAST card, rule g; non-owner fold) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at c55bcd3b80.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_PREDICT_PACKED.expdel2-44-trees.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_GBDT_PREDICT_PACKED (EXP:171 NEUTRAL; _PackedPredict, _build_packed_predict and ResidentGbdtModel._apply_all went with it; restored 2026-11-15 as a paused Apple fast programme, `fast` active again) deleted again 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_PREDICT_PACKED.purge-trees.patch


def _rows_of_planes(ctx: DeviceContext, mut planes: DeviceBuffer[DType.float32], mut rows: DeviceBuffer[DType.float32],
                    at: Int, n: Int, dim: Int) raises:
    """`dim` planes of `n` raw scores as `n` rows of `dim` words from word `at` of `rows`: the raw link's one launch.
    Waits."""
    var none_u64 = ctx.enqueue_create_buffer[DType.uint64](1)  # (the raw link writes neither)
    var none_i64 = ctx.enqueue_create_buffer[DType.int64](1)
    ctx.enqueue_function[resident_link_kernel](
        planes.unsafe_ptr(), rows.unsafe_ptr().unsafe_offset(at), none_u64.unsafe_ptr(), none_i64.unsafe_ptr(),
        Int32(n), Int32(dim), Int32(RESIDENT_RAW), Int32(0), Int32(0),
        grid_dim=min((n + LINK_BLOCK - 1) // LINK_BLOCK, 65535), block_dim=LINK_BLOCK,
    )
    ctx.synchronize()
    _ = none_u64^
    _ = none_i64^


struct ResidentGbdtModel(Movable):
    """One parsed model, its packed ensemble and its border lists on the
    device, plus the exact-size per-row workspace of the last call."""

    var ctx: DeviceContext
    var tm: TrainedModel
    var layout: CompressedIndexLayout
    var approx_dim: Int
    #: RAW input columns a call must hand over (`model_input_features`)
    var n_input_features: Int
    #: model columns after CTR expansion, `len(tm.fold_counts)`
    var n_columns: Int
    var needs_expansion: Bool
    var d_borders: DeviceBuffer[DType.float32]
    var oblivious: Bool
    var total_levels: Int
    var split_capacity: Int
    var total_leaves: Int
    #: `cf.offset` per level; the per-call word is this times `n_rows`
    var off_base: List[UInt32]
    var h_off: HostBuffer[DType.uint32]
    var d_off: DeviceBuffer[DType.uint32]
    var d_shift: DeviceBuffer[DType.uint32]
    var d_mask: DeviceBuffer[DType.uint32]
    var d_bin: DeviceBuffer[DType.uint32]
    var d_eq: DeviceBuffer[DType.uint8]
    var d_vals: DeviceBuffer[DType.float32]
    var workspace_rows: Int
    var h_x: Optional[HostBuffer[DType.float32]]
    var d_x: Optional[DeviceBuffer[DType.float32]]
    var d_cindex: Optional[DeviceBuffer[DType.uint32]]
    var d_cursor: Optional[DeviceBuffer[DType.float32]]
    var h_out: Optional[HostBuffer[DType.float32]]
    #: lane hr2-gbdt-host: the device staging + link workspace (raw input
    #: as handed over, per-column NaN treatment, the refusal word, and the
    #: three output planes the link writes in the caller's layout)
    var d_raw: Optional[DeviceBuffer[DType.float32]]
    var d_treat: Optional[DeviceBuffer[DType.int32]]
    var d_bad: Optional[DeviceBuffer[DType.int32]]
    var h_bad: Optional[HostBuffer[DType.int32]]
    var d_out_f32: Optional[DeviceBuffer[DType.float32]]
    var d_out_u64: Optional[DeviceBuffer[DType.uint64]]
    var d_out_i64: Optional[DeviceBuffer[DType.int64]]
    #: lane gbdt-host-loops-12: the CTR expansion's device plan
    #: (`gbdt/models/kernel/resident_ctr.mojo`), built on the first predict
    #: of a model that needs it
    var ctr: Optional[ResidentCtrPlan]
    #: the tree-CTR (feature combination) columns' device plan
    #: (`gbdt/models/kernel/combination_code.mojo`), built with `ctr` on the
    #: first predict of a model that carries combination maps
    var comb: Optional[ResidentCombinationPlan]
    #: lane fix-gbdt-prebinned-infer (`IDN_NS_RESIDENT_PACK`): a
    #: Depthwise / Lossguide ensemble packed once, at the first predict
    var ns_pack: Optional[NsResidentPack]

    def __init__(out self, text: String) raises:
        var tm = load_model_text(text)
        # the refusals `predict_floats` makes before any device work, made
        # once here so a model this door cannot apply is refused at prepare
        if (
            len(tm.tensor_ctr_registry.features) != 0
            and len(tm.ctr_tables) != 0
        ):
            raise Error(
                "a model that holds both one-feature and combined-feature"
                " categorical statistics (CTRs) cannot be applied"
            )
        if tm.ctr_column_count != len(tm.ctr_tables):
            raise Error(
                "predict_floats cannot apply a model with "
                + String(tm.ctr_column_count)
                + " CTR columns and "
                + String(len(tm.ctr_tables))
                + " CTR tables: a CTR value is a statistic of the LEARN"
                " pool, and scoring a new row needs the final CTR tables"
                " their model file carries (ctr_data.hash_map in"
                " save_model(format='json')). Refused rather than scored"
                " against a grid the rows were never mapped onto"
            )
        if not tm.combination_ctrs.is_empty() and (
            len(tm.tensor_ctr_registry.features) != 0
        ):
            raise Error(
                "a model carries either a tensor CTR registry or combination"
                " maps, never both"
            )
        var approx_dim = model_approx_dim(tm.model)
        var n_input_features = model_input_features(tm)
        # the section is checked once here, so a model whose combination
        # maps this door cannot apply is refused at prepare
        tm.combination_ctrs.check(n_input_features, len(tm.fold_counts))
        var n_columns = len(tm.fold_counts)
        if len(tm.borders) != n_columns:
            raise Error(
                "fold_counts has "
                + String(n_columns)
                + " entries for "
                + String(len(tm.borders))
                + " feature border lists"
            )
        # `_build_cindex_from_floats` lays the index out from the fold
        # counts alone; `predict` lays it out with the one-hot flags, which
        # only set the predicate each level is checked against. The
        # offsets, masks and shifts agree, and this one layout serves both.
        var layout = build_layout(tm.fold_counts, tm.one_hot)
        var ctx = process_ctx[_DEVCTX_SLOT]()

        # the border slabs, uploaded once
        var h_borders = ctx.enqueue_create_host_buffer[DType.float32](
            n_columns * BORDER_SLAB
        )
        var hb = h_borders.unsafe_ptr()
        for f in range(n_columns):  # small-loop(n_columns: model columns): checks each column's border count against the slab, model parameters
            if len(tm.borders[f]) >= BORDER_SLAB:
                raise Error(
                    "feature " + String(f) + " has "
                    + String(len(tm.borders[f]))
                    + " borders; the staging slab holds "
                    + String(BORDER_SLAB - 1)
                )
            hb.unsafe_store(f * BORDER_SLAB, Float32(len(tm.borders[f])))
            for b in range(len(tm.borders[f])):
                hb.unsafe_store(f * BORDER_SLAB + 1 + b, tm.borders[f][b])
        var d_borders = ctx.enqueue_create_buffer[DType.float32](
            n_columns * BORDER_SLAB
        )
        ctx.enqueue_copy(dst_buf=d_borders, src_ptr=hb)

        # the oblivious pack, `predict`'s, once
        var oblivious = tm.model.is_oblivious()
        var total_levels = 0
        var total_leaves = 0
        if oblivious:
            for t in range(tm.model.size()):  # small-loop(tm.model.size: trees): sums the per-tree depths for slab sizes, model metadata
                total_levels += tm.model.weak_models[t].structure.get_depth()
                total_leaves += (
                    (1 << tm.model.weak_models[t].structure.get_depth())
                    * approx_dim
                )
        var split_capacity = max(total_levels, 1)
        var leaf_capacity = max(total_leaves, 1)
        var off_base = List[UInt32]()
        var h_off = ctx.enqueue_create_host_buffer[DType.uint32](split_capacity)
        var h_shift = ctx.enqueue_create_host_buffer[DType.uint32](
            split_capacity
        )
        var h_mask = ctx.enqueue_create_host_buffer[DType.uint32](split_capacity)
        var h_bin = ctx.enqueue_create_host_buffer[DType.uint32](split_capacity)
        var h_eq = ctx.enqueue_create_host_buffer[DType.uint8](split_capacity)
        var h_vals = ctx.enqueue_create_host_buffer[DType.float32](
            leaf_capacity
        )
        h_off.unsafe_ptr().unsafe_store(0, UInt32(0))
        h_shift.unsafe_ptr().unsafe_store(0, UInt32(0))
        h_mask.unsafe_ptr().unsafe_store(0, UInt32(0))
        h_bin.unsafe_ptr().unsafe_store(0, UInt32(0))
        h_eq.unsafe_ptr().unsafe_store(0, UInt8(0))
        h_vals.unsafe_ptr().unsafe_store(0, Float32(0.0))
        if oblivious:
            var lvl = 0
            var leaf = 0
            for t in range(tm.model.size()):  # small-loop(tm.model.size: trees): stages each tree's split descriptors once at prepare, model parameters
                ref weak = tm.model.weak_models[t]
                var depth = weak.structure.get_depth()
                for level in range(depth):  # small-loop(depth: levels of one tree): one split descriptor per level, model parameters
                    ref cf = layout.features[
                        Int(weak.structure.splits[level].feature_id)
                    ]
                    off_base.append(cf.offset)
                    h_shift.unsafe_ptr().unsafe_store(lvl, cf.shift)
                    h_mask.unsafe_ptr().unsafe_store(lvl, cf.mask)
                    h_bin.unsafe_ptr().unsafe_store(
                        lvl, UInt32(Int(weak.structure.splits[level].bin_idx))
                    )
                    # the predicate comes off the model and the layout only
                    # confirms it (`predict`'s check, same text)
                    var take_bin = (
                        Int(weak.structure.splits[level].split_type)
                        == BIN_SPLIT_TAKE_BIN
                    )
                    if take_bin != cf.one_hot_feature:
                        raise Error(
                            "tree " + String(t) + " level " + String(level)
                            + " is a "
                            + String("TakeBin" if take_bin else "TakeGreater")
                            + " split on feature "
                            + String(Int(weak.structure.splits[level].feature_id))
                            + ", which the layout says is "
                            + String(
                                "one-hot" if cf.one_hot_feature else "ordered"
                            )
                        )
                    h_eq.unsafe_ptr().unsafe_store(
                        lvl, UInt8(1) if take_bin else UInt8(0)
                    )
                    lvl += 1
                var n_values = (1 << depth) * approx_dim
                for i in range(n_values):  # small-loop(n_values: leaves of one tree): stages one tree's leaf values once at prepare, model parameters
                    var v = Float32(0.0)
                    if i < len(weak.leaf_values):
                        v = weak.leaf_values[i]
                    h_vals.unsafe_ptr().unsafe_store(leaf + i, v)
                leaf += n_values
        var d_off = ctx.enqueue_create_buffer[DType.uint32](split_capacity)
        var d_shift = ctx.enqueue_create_buffer[DType.uint32](split_capacity)
        var d_mask = ctx.enqueue_create_buffer[DType.uint32](split_capacity)
        var d_bin = ctx.enqueue_create_buffer[DType.uint32](split_capacity)
        var d_eq = ctx.enqueue_create_buffer[DType.uint8](split_capacity)
        var d_vals = ctx.enqueue_create_buffer[DType.float32](leaf_capacity)
        ctx.enqueue_copy(dst_buf=d_shift, src_ptr=h_shift.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_mask, src_ptr=h_mask.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_bin, src_ptr=h_bin.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_eq, src_ptr=h_eq.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_vals, src_ptr=h_vals.unsafe_ptr())
        ctx.synchronize()
        _ = h_borders^
        _ = h_shift^
        _ = h_mask^
        _ = h_bin^
        _ = h_eq^
        _ = h_vals^

        self.approx_dim = approx_dim
        self.n_input_features = n_input_features
        self.n_columns = n_columns
        self.needs_expansion = (
            len(tm.tensor_ctr_registry.features) != 0
            or len(tm.ctr_tables) != 0
            or not tm.combination_ctrs.is_empty()
        )
        self.oblivious = oblivious
        self.total_levels = total_levels
        self.split_capacity = split_capacity
        self.total_leaves = total_leaves
        self.off_base = off_base^
        self.layout = layout^
        self.tm = tm^
        self.d_borders = d_borders^
        self.h_off = h_off^
        self.d_off = d_off^
        self.d_shift = d_shift^
        self.d_mask = d_mask^
        self.d_bin = d_bin^
        self.d_eq = d_eq^
        self.d_vals = d_vals^
        self.workspace_rows = 0
        self.h_x = Optional[HostBuffer[DType.float32]]()
        self.d_x = Optional[DeviceBuffer[DType.float32]]()
        self.d_cindex = Optional[DeviceBuffer[DType.uint32]]()
        self.d_cursor = Optional[DeviceBuffer[DType.float32]]()
        self.h_out = Optional[HostBuffer[DType.float32]]()
        self.d_raw = Optional[DeviceBuffer[DType.float32]]()
        self.d_treat = Optional[DeviceBuffer[DType.int32]]()
        self.d_bad = Optional[DeviceBuffer[DType.int32]]()
        self.h_bad = Optional[HostBuffer[DType.int32]]()
        self.d_out_f32 = Optional[DeviceBuffer[DType.float32]]()
        self.d_out_u64 = Optional[DeviceBuffer[DType.uint64]]()
        self.d_out_i64 = Optional[DeviceBuffer[DType.int64]]()
        self.ctr = Optional[ResidentCtrPlan]()
        self.comb = Optional[ResidentCombinationPlan]()
        self.ns_pack = Optional[NsResidentPack]()
        self.ctx = ctx^

    def __deinit__(deinit self):
        # every buffer before the context it was created on (DEVIATION 1946)
        _ = self.ns_pack^
        _ = self.comb^
        _ = self.ctr^
        _ = self.d_out_i64^
        _ = self.d_out_u64^
        _ = self.d_out_f32^
        _ = self.h_bad^
        _ = self.d_bad^
        _ = self.d_treat^
        _ = self.d_raw^
        _ = self.h_out^
        _ = self.d_cursor^
        _ = self.d_cindex^
        _ = self.d_x^
        _ = self.h_x^
        _ = self.d_vals^
        _ = self.d_eq^
        _ = self.d_bin^
        _ = self.d_mask^
        _ = self.d_shift^
        _ = self.d_off^
        _ = self.h_off^
        _ = self.d_borders^
        # DEVIATION 3010 (DEVIATION 2520's drain): the frees enqueued by the
        # releases above must complete before the context is destroyed, or
        # the runtime allocator's lock is left held and the next context's
        # first allocation never returns. Host-side drain; no output bit.
        try:
            self.ctx.synchronize()
        except:
            pass
        _ = self.ctx^

    def _prepare_workspace(mut self, n_rows: Int) raises:
        """The exact-size per-row set, retained while the row count
        repeats (FOREST-IO-REUSE-1's rule: no high-water cache, a new size
        releases the old set first)."""
        if self.workspace_rows == n_rows:
            return
        self._drop_workspace()
        try:
            self.d_x = self.ctx.enqueue_create_buffer[DType.float32](
                n_rows * self.n_columns
            )
            self.d_cindex = self.ctx.enqueue_create_buffer[DType.uint32](
                n_rows * self.layout.columns
            )
            self.d_cursor = self.ctx.enqueue_create_buffer[DType.float32](
                self.approx_dim * n_rows
            )
            self.d_raw = self.ctx.enqueue_create_buffer[DType.float32](
                n_rows * self.n_columns
            )
            self.d_out_f32 = self.ctx.enqueue_create_buffer[
                DType.float32
            ]((self.approx_dim + 1) * n_rows)
            self.d_out_u64 = self.ctx.enqueue_create_buffer[DType.uint64](
                2 * n_rows
            )
            self.d_out_i64 = self.ctx.enqueue_create_buffer[DType.int64](
                n_rows
            )
            if not self.d_treat:
                var ht = self.ctx.enqueue_create_host_buffer[DType.int32](
                    max(self.n_columns, 1)
                )
                self.ctx.synchronize()
                var htp = ht.unsafe_ptr()
                for f in range(self.n_columns):  # small-loop(self.n_columns: model columns): one NaN-treatment code per column, launch arguments
                    var t = Int32(STAGE_SKIP)
                    if len(self.tm.borders[f]) != 0:
                        t = Int32(NAN_TREATMENT_AS_IS)
                        if len(self.tm.nan_treatment) == self.n_columns:
                            t = Int32(self.tm.nan_treatment[f])
                    htp.unsafe_store(f, t)
                var dt = self.ctx.enqueue_create_buffer[DType.int32](
                    max(self.n_columns, 1)
                )
                self.ctx.enqueue_copy(dst_buf=dt, src_buf=ht)
                self.d_treat = dt^
                self.d_bad = self.ctx.enqueue_create_buffer[DType.int32](1)
                self.h_bad = self.ctx.enqueue_create_host_buffer[
                    DType.int32
                ](1)
                self.ctx.synchronize()
                _ = ht^
        except e:
            self.ctx.synchronize()
            self._drop_workspace()
            raise e
        self.workspace_rows = n_rows

    def _drop_workspace(mut self):
        """The per-row set released (every launch that read it is drained)."""
        self.d_out_i64 = None
        self.d_out_u64 = None
        self.d_out_f32 = None
        self.d_raw = None
        self.h_out = None
        self.d_cursor = None
        self.d_cindex = None
        self.d_x = None
        self.h_x = None
        self.workspace_rows = 0

    def _apply(mut self, n_rows: Int, start: Int) raises:
        """`predict`'s device work over the resident pack: the cursor
        seeded at the bias (or the rows' own `start`), one `compute_bins_and_add_kernel` per tree in
        tree order, no drain between trees. A non-symmetric ensemble takes
        `predict` itself."""
        ref ctx = self.ctx
        if not self.oblivious:
            comptime if IDN_NS_RESIDENT_PACK:
                # `predict`'s non-symmetric arm over the held pack: the same
                # cursor seed, the same kernels in tree order, one drain;
                # the per-call layout build, node staging, allocations and
                # uploads are gone (`NsResidentPack`)
                if not self.ns_pack:
                    self.ns_pack = NsResidentPack(
                        ctx, self.layout, self.tm.model.non_symmetric_models
                    )
                seed_cursor(ctx, self.d_cursor.value(), self.tm.model.bias, self.tm.model.bias_rest, n_rows, self.approx_dim, start)
                ns_resident_apply(
                    ctx, self.ns_pack.value(), self.d_cindex.value(), n_rows,
                    self.d_cursor.value(),
                )
                return
            predict(
                self.tm.model, ctx, n_rows, self.tm.fold_counts,
                self.d_cindex.value(), self.d_cursor.value(),
                one_hot=self.tm.one_hot, start=start,
            )
            return
        seed_cursor(ctx, self.d_cursor.value(), self.tm.model.bias, self.tm.model.bias_rest, n_rows, self.approx_dim, start)
        if self.tm.model.size() == 0:
            return
        var ho = self.h_off.unsafe_ptr()
        if self.total_levels == 0:
            ho.unsafe_store(0, UInt32(0))
        for lvl in range(self.total_levels):
            ho.unsafe_store(lvl, self.off_base[lvl] * UInt32(n_rows))
        ctx.enqueue_copy(dst_buf=self.d_off, src_ptr=ho)
        var wide = (n_rows + AFCL_PREDICT_BLOCK - 1) // AFCL_PREDICT_BLOCK
        if wide > 1024:
            wide = 1024
        # TOMBSTONE: MOJOLEARN_TREES_C50_GB_PACKED (DELETE-ARM, opt-in arm, no A/B recorded, rule a; non-owner fold) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at 64dbc2ee5f.
        # Restore: git apply experiments/removed/MOJOLEARN_TREES_C50_GB_PACKED.expdel2-44-trees.patch; record in docs/TOMBSTONES.md.
        var lvl = 0
        var leaf = 0
        comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL and not FAST_PREDICT_FOUR:  # fast NVIDIA/AMD: the four-tree loop below (fast_pass_switches.mojo)
            for t0 in range(self.tm.model.size()):
                ref weak = self.tm.model.weak_models[t0]
                var depth = weak.structure.get_depth()
                var split_offset = lvl if depth > 0 else 0
                ctx.enqueue_function[compute_bins_and_add_kernel](
                    self.d_cindex.value().unsafe_ptr(),
                    self.d_off.unsafe_ptr().unsafe_offset(split_offset),
                    self.d_shift.unsafe_ptr().unsafe_offset(split_offset),
                    self.d_mask.unsafe_ptr().unsafe_offset(split_offset),
                    self.d_bin.unsafe_ptr().unsafe_offset(split_offset),
                    self.d_eq.unsafe_ptr().unsafe_offset(split_offset),
                    Int32(depth), self.d_vals.unsafe_ptr().unsafe_offset(leaf),
                    Int32(n_rows), self.d_cursor.value().unsafe_ptr(),
                    Int32(self.approx_dim), Int32(n_rows),
                    grid_dim=(wide, self.approx_dim, 1),
                    block_dim=(AFCL_PREDICT_BLOCK, 1, 1),
                )
                lvl += depth
                leaf += (1 << depth) * self.approx_dim
            return
        # TOMBSTONE: MOJOLEARN_IDN_GBDT_APPLY_WIDE (DELETE-ARM, opt-in candidate arm, no A/B recorded, rule a) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at d0c26dae37.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_GBDT_APPLY_WIDE.patch; record in docs/TOMBSTONES.md.
        var t = 0
        while t < self.tm.model.size():
            var count = min(4, self.tm.model.size() - t)
            var d0 = self.tm.model.weak_models[t].structure.get_depth()
            var d1 = self.tm.model.weak_models[t + 1].structure.get_depth() if count > 1 else 0
            var d2 = self.tm.model.weak_models[t + 2].structure.get_depth() if count > 2 else 0
            var d3 = self.tm.model.weak_models[t + 3].structure.get_depth() if count > 3 else 0
            # lane/fam2-gbdt fix: the group's records start at `lvl` whenever
            # ANY of its trees has a level. This read `lvl if d0 > 0 else 0`,
            # which handed a group led by a constant tree the ensemble's
            # first records instead of its own.
            var split_offset = lvl if d0 + d1 + d2 + d3 > 0 else 0
            ctx.enqueue_function[compute_bins_and_add_four_kernel](
                self.d_cindex.value().unsafe_ptr(),
                self.d_off.unsafe_ptr().unsafe_offset(split_offset),
                self.d_shift.unsafe_ptr().unsafe_offset(split_offset),
                self.d_mask.unsafe_ptr().unsafe_offset(split_offset),
                self.d_bin.unsafe_ptr().unsafe_offset(split_offset),
                self.d_eq.unsafe_ptr().unsafe_offset(split_offset),
                Int32(d0), Int32(d1), Int32(d2), Int32(d3), Int32(count),
                self.d_vals.unsafe_ptr().unsafe_offset(leaf),
                Int32(n_rows),
                self.d_cursor.value().unsafe_ptr(),
                Int32(self.approx_dim),
                Int32(n_rows),
                grid_dim=(wide, self.approx_dim, 1),
                block_dim=(AFCL_PREDICT_BLOCK, 1, 1),
            )
            lvl += d0 + d1 + d2 + d3
            leaf += (
                (1 << d0) + (1 << d1 if count > 1 else 0)
                + (1 << d2 if count > 2 else 0)
                + (1 << d3 if count > 3 else 0)
            ) * self.approx_dim
            t += count

    # TOMBSTONE: MOJOLEARN_AFT_P05 (never-run Apple FAST programme card; restored 2026-11-15 as a paused Apple fast programme, `fast` active again) deleted again 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFT_P05.purge-trees.patch

    def _quantize(
        mut self,
        src: MutPointer[Float32, MutUntrackedOrigin],
        n_rows: Int,
        row_major: Bool,
        input_on_device: Bool,
    ) raises:
        """The caller's rows as the compressed index, in the prepared
        workspace: the input up as handed over, NaNs substituted and the
        columns laid out, one binarize launch per bordered feature. Enqueue
        only; `d_bad` holds the refusal word. Once per call."""
        ref ctx = self.ctx
        var n_cols = self.n_columns
        enqueue_fill(ctx, self.d_bad.value(), STAGE_NO_BAD)
        enqueue_fill(ctx, self.d_cindex.value(), UInt32(0))
        if n_rows * n_cols > 0:
            # `input_on_device`: the CTR expansion already wrote the model
            # columns into `d_raw` (column-major), stream-ordered before
            # this staging
            if not input_on_device:
                # THE FOLD X WORD (core/fold_x_device.mojo; lane
                # vdf-scope-trees2b): a negative address names a fold
                # slot of the x_prep store that a model-selection member
                # took on the device (row-major rows, as `row_major`
                # says); one device copy into `d_raw`, the same words the
                # host upload of the gathered rows writes. A host address
                # is the old upload, unchanged.
                if Int(src) < 0:
                    fold_x_fill(ctx, self.d_raw.value(), Int(src), n_rows * n_cols)
                else:
                    ctx.enqueue_copy(
                        dst_buf=self.d_raw.value(),
                        src_ptr=rebind[Pointer[Float32, MutAnyOrigin]](src),
                    )
            var total = n_rows * n_cols
            var blocks = min((total + STAGE_BLOCK - 1) // STAGE_BLOCK, 65535)
            ctx.enqueue_function[resident_stage_kernel](
                self.d_raw.value().unsafe_ptr(),
                self.d_x.value().unsafe_ptr(),
                self.d_treat.value().unsafe_ptr(),
                self.d_bad.value().unsafe_ptr(),
                Int32(n_rows), Int32(n_cols),
                Int32(1 if row_major else 0),
                grid_dim=blocks, block_dim=STAGE_BLOCK,
            )
        comptime BIN_GRID = BINARIZE_BLOCK_SIZE * BINARIZE_DOCS_PER_THREAD
        for f in range(n_cols):
            if len(self.tm.borders[f]) == 0:
                continue
            ref cf = self.layout.features[f]
            ctx.enqueue_function[binarize_float_feature_kernel](
                Int32(Int(cf.offset) * n_rows), cf.mask, cf.shift,
                self.d_x.value().unsafe_ptr().unsafe_offset(f * n_rows), Int32(n_rows),
                self.d_borders.unsafe_ptr().unsafe_offset(f * BORDER_SLAB),
                self.d_cindex.value().unsafe_ptr(),
                grid_dim=(n_rows + BIN_GRID - 1) // BIN_GRID,
                block_dim=(BINARIZE_BLOCK_SIZE, 1, 1),
            )

    def oob_curve(
        mut self, x: MutPointer[Float32, MutUntrackedOrigin], n_rows: Int, y: Int, w: Int, start: Int, n_stages: Int,
        class_stages: Bool, seed: UInt64, loss: Int, subsample: Float32, alpha: UInt64, dst: Int,
    ) raises:
        """XG_RESIDENT_OOB (audit w1072a): GradientBoosting's out-of-bag curve of this model over the rows it was fitted
        on (`x` row-major, a host address or a slot's word), the scores never leaving the device: the stages' raw
        scores captured in one pass over the trees (`predict_capture`), the initial prediction's behind them (one for
        every row, or each row's own `start`), then the curve (gbdt/gb_oob_device.mojo) into the `n_stages` + 1 float64
        words at `dst`. Once per fit with subsample < 1; the per-row set is released after it, as such a fit left none."""
        if n_rows <= 0 or n_stages < 1 or n_rows * n_stages > 2147483647:
            raise Error("gbdt out-of-bag curve: " + String(n_rows) + " rows by " + String(n_stages)
                        + " stages; both must be positive and their product at most 2147483647")
        if self.needs_expansion:
            raise Error("gbdt out-of-bag curve: a scikit-learn class's model holds no categorical columns")
        self._prepare_workspace(n_rows)
        ref ctx = self.ctx
        var dim = self.approx_dim
        var behind = n_rows * n_stages * dim  # where the initial prediction's scores begin
        try:
            self._quantize(x, n_rows, True, False)
            var staged = ctx.enqueue_create_buffer[DType.float32](behind + (n_rows if start != 0 else 1) * dim)
            # one output column: a capture's layout is the curve's own, so it is captured in place
            var planes = ctx.enqueue_create_buffer[DType.float32](behind if dim > 1 else 1)
            if dim > 1:
                self._capture(n_rows, start, n_stages, class_stages, planes)
                _rows_of_planes(ctx, planes, staged, 0, n_rows * n_stages, dim)
            else:
                self._capture(n_rows, start, n_stages, class_stages, staged)
            _ = planes^  # (both waited)
            if start == 0:
                var one = staged.create_sub_buffer[DType.float32](behind, dim)
                seed_cursor(ctx, one, self.tm.model.bias, self.tm.model.bias_rest, 1, dim)
            elif dim > 1:
                seed_cursor(ctx, self.d_cursor.value(), self.tm.model.bias, self.tm.model.bias_rest, n_rows, dim, start)
                _rows_of_planes(ctx, self.d_cursor.value(), staged, behind, n_rows, dim)
            else:
                var own = staged.create_sub_buffer[DType.float32](behind, n_rows)
                seed_cursor(ctx, own, self.tm.model.bias, self.tm.model.bias_rest, n_rows, 1, start)
            ctx.enqueue_copy(dst_buf=self.h_bad.value(), src_buf=self.d_bad.value())
            gb_oob_curve_device(ctx, staged, y, w, n_rows, n_stages, dim, seed, loss, subsample, alpha, dst,
                                1 if start != 0 else 0)  # (waits)
            _ = staged^
        except e:
            ctx.synchronize()
            raise e
        var first = Int(self.h_bad.value().unsafe_ptr().unsafe_load(0))
        self._drop_workspace()
        if first != Int(STAGE_NO_BAD):
            raise Error("There are NaNs in feature number " + String(first)
                        + " but there were no NaNs in the learn dataset")

    def _capture(mut self, n_rows: Int, start: Int, n_stages: Int, class_stages: Bool,
                 mut stage: DeviceBuffer[DType.float32]) raises:
        """The raw scores after each stage into `stage`, plane-major over rows x stages (gbdt/models/kernel/
        stage_capture.mojo), from the quantized rows of the workspace. Waits."""
        ref ctx = self.ctx
        if class_stages:
            predict_capture[PREDICT_CAPTURE_CLASS_STAGES](
                self.tm.model, ctx, n_rows, self.tm.fold_counts, self.d_cindex.value(), self.d_cursor.value(), stage,
                n_stages, one_hot=self.tm.one_hot, start=start,
            )
        else:
            predict_capture[PREDICT_CAPTURE_STAGED](
                self.tm.model, ctx, n_rows, self.tm.fold_counts, self.d_cindex.value(), self.d_cursor.value(), stage,
                n_stages, one_hot=self.tm.one_hot, start=start,
            )

    def _predict_device(
        mut self,
        src: MutPointer[Float32, MutUntrackedOrigin],
        n_rows: Int,
        row_major: Bool,
        out_f32: MutPointer[Float32, MutUntrackedOrigin],
        out_f64: MutPointer[Float64, MutUntrackedOrigin],
        out_i64: MutPointer[Int64, MutUntrackedOrigin],
        mode: Int,
        input_on_device: Bool = False,
        start: Int = 0,
    ) raises -> Int:
        """Lane hr2-gbdt-host: the whole call on the device. The input
        goes up as handed over, `resident_stage_kernel` substitutes and
        lays it out, the binarize launches and `_apply` run as before,
        `resident_link_kernel` writes the caller's output, and ONE copy
        brings it into the caller's array; the refusal word rides the
        same drain. The mode refusals are made before any device work."""
        var dim = self.approx_dim
        var width: Int
        if mode == RESIDENT_CLASSES_BINARY:
            if dim != 1:
                raise Error("binary class prediction requires one model dimension")
            width = 1
        elif mode == RESIDENT_RAW:
            width = dim
        elif mode == RESIDENT_SIGMOID_PAIR:
            if dim != 1:
                raise Error(
                    "gbdt_resident_predict: the sigmoid pair is the"
                    " one-dimensional Logloss / CrossEntropy transform; this"
                    " model has dim " + String(dim)
                )
            width = 2
        elif mode == LINK_EXP:
            width = dim
        elif mode == LINK_LOG_SOFTMAX or mode == LINK_CLASS_SOFTMAX or mode == LINK_CLASS_CODES:
            # (lane w1067) a scikit-learn classifier of three classes or more: one score column a class, the softmax
            # over the model's columns as they are (gbdt/models/kernel/resident_link.mojo)
            if dim < 2:
                raise Error("gbdt_resident_predict: a class link needs a model of one score column a class; this one "
                            + "has dim " + String(dim))
            width = 1 if mode == LINK_CLASS_CODES else dim
        elif mode == LINK_LOG_PAIR or mode == LINK_LOG_PAIR_TWICE or mode == LINK_RAW_TWICE:
            if dim != 1:
                raise Error("gbdt_resident_predict: a binary link needs a one-dimensional model; this one has dim "
                            + String(dim))
            width = 1 if mode == LINK_RAW_TWICE else 2
        elif mode == LINK_CLASS_BINARY or mode == LINK_CLASS_PINNED or mode == LINK_CLASS_OVA:
            width = 1
        elif mode == LINK_LOG_SIGMOID:
            width = dim
        elif mode == LINK_LOG_PINNED:
            width = dim + 1
        else:
            if dim < 2:
                raise Error(
                    "gbdt_predict_multi: a probability mode needs a"
                    " multi-dimensional model; this one has dim " + String(dim)
                    + ". A two-class problem's link is the sigmoid, which"
                    " Logloss's own predict_proba applies."
                )
            if mode != RESIDENT_SOFTMAX and mode != RESIDENT_SIGMOID:
                raise Error("gbdt_resident_predict: unknown mode " + String(mode))
            width = dim + 1 if mode == RESIDENT_SOFTMAX else dim
        ref ctx = self.ctx
        try:
            self._quantize(src, n_rows, row_major, input_on_device)
            self._apply(n_rows, start)
            var link_blocks = min((n_rows + LINK_BLOCK - 1) // LINK_BLOCK, 65535)
            # the scikit-learn classes' links (lane w833: they ran only behind the per-call parse of the model text,
            # which transposed the caller's rows on the host and could not read a slot), each its own kernel
            var cursor = self.d_cursor.value().unsafe_ptr()
            var linked = self.d_out_f32.value().unsafe_ptr()
            if mode == LINK_EXP:
                ctx.enqueue_function[exp_link_kernel](
                    cursor, linked, Int32(n_rows), Int32(dim), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_LOG_SOFTMAX:
                ctx.enqueue_function[class_softmax_link_kernel[True]](
                    cursor, linked, Int32(n_rows), Int32(dim), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_CLASS_SOFTMAX:
                ctx.enqueue_function[class_softmax_link_kernel[False]](
                    cursor, linked, Int32(n_rows), Int32(dim), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_CLASS_CODES:
                # int32 codes in the float32 buffer's 4-byte words (the caller's int32 answer), as
                # gbdt/train.mojo `predict_capture_linked_into`
                ctx.enqueue_function[class_codes_link_kernel](
                    cursor, linked.unsafe_bitcast[Int32](), Int32(n_rows), Int32(dim),
                    grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_LOG_PAIR:
                ctx.enqueue_function[log_pair_link_kernel](
                    cursor, linked, Int32(n_rows), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_CLASS_BINARY:  # (lane w1057) GradientBoosting's predict of a classification loss
                ctx.enqueue_function[class_value_link_kernel[LINK_CLASS_BINARY]](
                    cursor, linked, Int32(n_rows), Int32(dim), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_CLASS_PINNED:
                ctx.enqueue_function[class_value_link_kernel[LINK_CLASS_PINNED]](
                    cursor, linked, Int32(n_rows), Int32(dim), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_CLASS_OVA:
                ctx.enqueue_function[class_value_link_kernel[LINK_CLASS_OVA]](
                    cursor, linked, Int32(n_rows), Int32(dim), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_LOG_SIGMOID:
                ctx.enqueue_function[log_sigmoid_link_kernel](
                    cursor, linked, Int32(n_rows), Int32(dim), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_LOG_PINNED:
                ctx.enqueue_function[log_pinned_link_kernel](
                    cursor, linked, Int32(n_rows), Int32(dim), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_RAW_TWICE:
                ctx.enqueue_function[twice_link_kernel[False]](
                    cursor, linked, Int32(n_rows), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            elif mode == LINK_LOG_PAIR_TWICE:
                ctx.enqueue_function[twice_link_kernel[True]](
                    cursor, linked, Int32(n_rows), grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            else:
                ctx.enqueue_function[resident_link_kernel](
                    cursor,
                    linked,
                    self.d_out_u64.value().unsafe_ptr(),
                    self.d_out_i64.value().unsafe_ptr(),
                    Int32(n_rows), Int32(dim), Int32(mode),
                    Int32(1 if RESIDENT_SABOTAGE else 0),
                    Int32(1 if PAIR_SABOTAGE else 0),
                    grid_dim=link_blocks, block_dim=LINK_BLOCK,
                )
            ctx.enqueue_copy(
                dst_buf=self.h_bad.value(), src_buf=self.d_bad.value()
            )
            if mode == RESIDENT_CLASSES_BINARY:
                var v = self.d_out_i64.value().create_sub_buffer[DType.int64](
                    0, n_rows
                )
                ctx.enqueue_copy(
                    dst_ptr=rebind[Pointer[Int64, MutAnyOrigin]](out_i64),
                    src_buf=v,
                )
                ctx.synchronize()
            elif mode == RESIDENT_SIGMOID_PAIR and Int(out_f64) < 0:
                # THE DEVICE HAND-OFF's dst (lane w1041; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT): a negative output
                # address names a slot of the hand-off store, as `src` above (here and in the float32 branch below: one
                # compare a call, and it waits as the download does). A slot holds float32 words: the pair rounded once,
                # as the caller's cast of the float64 pair rounds it
                fold_x_wide_store(ctx, self.d_out_u64.value(), Int(out_f64), 2 * n_rows)
            elif mode == RESIDENT_SIGMOID_PAIR:
                var v2 = self.d_out_u64.value().create_sub_buffer[DType.uint64](
                    0, 2 * n_rows
                )
                ctx.enqueue_copy(
                    dst_ptr=rebind[Pointer[UInt64, MutAnyOrigin]](
                        out_f64.unsafe_bitcast[UInt64]()
                    ),
                    src_buf=v2,
                )
                ctx.synchronize()
            elif Int(out_f32) < 0:
                fold_x_store_into(ctx, Int(out_f32), self.d_out_f32.value(), width * n_rows)
            else:
                var v3 = self.d_out_f32.value().create_sub_buffer[
                    DType.float32
                ](0, width * n_rows)
                ctx.enqueue_copy(
                    dst_ptr=rebind[Pointer[Float32, MutAnyOrigin]](out_f32),
                    src_buf=v3,
                )
                ctx.synchronize()
        except e:
            ctx.synchronize()
            raise e
        var first = Int(self.h_bad.value().unsafe_ptr().unsafe_load(0))
        if first != Int(STAGE_NO_BAD):
            raise Error(
                "There are NaNs in feature number " + String(first)
                + " but there were no NaNs in the learn dataset"
            )
        return width

    def predict_into(
        mut self,
        x: MutPointer[Float32, MutUntrackedOrigin],
        n_rows: Int,
        out_f32: MutPointer[Float32, MutUntrackedOrigin],
        out_f64: MutPointer[Float64, MutUntrackedOrigin],
        out_i64: MutPointer[Int64, MutUntrackedOrigin],
        mode: Int,
        row_major: Bool = False,
        start: Int = 0,
    ) raises -> Int:
        """`start` (lane w1072): the rows' own starting scores (gbdt/methods/doc_parallel_boosting.mojo `seed_cursor`),
        0 none. One call: stage, upload once, quantize, apply, read back once,
        transform on the host. `x` holds `n_rows` rows of
        `n_input_features` raw columns, COLUMN-MAJOR unless `row_major`.
        Returns the width written per row. Raw/softmax/sigmoid write float32,
        `RESIDENT_SIGMOID_PAIR` writes float64, and the three class modes
        write int64 codes."""
        if n_rows <= 0:
            raise Error("gbdt_resident_predict: n_rows must be positive")
        if not self.needs_expansion:
            self._prepare_workspace(n_rows)
            # lane hr2-gbdt-host's device staging and link are the only route
            # (cpu-gpu-cleanup t-gbdt: the `MOJOLEARN_HR2_OLD_LINK` host staging
            # and host link across the thread pool are deleted)
            return self._predict_device(
                x, n_rows, row_major, out_f32, out_f64, out_i64, mode, start=start
            )
        if start != 0:
            raise Error("a model that starts from an estimator holds no categorical columns")
        # their CalcCtrs ahead of the quantizer, ON THE DEVICE (lane
        # gbdt-host-loops-12, `gbdt/models/kernel/resident_ctr.mojo`): the raw
        # input goes up as handed over (row- or column-major: no host
        # transpose), the expansion writes the model columns column-major into
        # `d_raw`, and the staging below reads them there. The same statements
        # as `predict_floats`' host `expand_raw_columns` /
        # `expand_for_model_apply`, so the same words. The refusal words come
        # home with one drain, before the predict, so a bad category code is
        # refused before anything else (the host order).
        if not self.ctr:
            var tensor_tables = List[TTensorCtrApplyTable]()
            ref reg = self.tm.tensor_ctr_registry
            # driver-loop: over the registered tensor CTR model columns (model structure)
            for i in range(len(reg.features)):  # small-loop(features: registered tensor CTR model columns): builds the apply plan once per model
                if reg.features[i].model_column != reg.first_model_column + i:
                    raise Error("tensor CTR registry model columns are not contiguous")
                tensor_tables.append(reg.features[i].table.apply_table())
            # the simple plan covers the BASE columns (raw and simple CTR);
            # the tree-CTR columns are the model's last and have their own
            # plan. A model without them takes the base plan over every
            # column, as before.
            var n_comb = len(self.tm.combination_ctrs.tables)
            if n_comb == 0:
                self.ctr = ResidentCtrPlan(
                    self.ctx, self.tm.ctr_tables, tensor_tables, self.n_columns,
                    self.tm.one_hot, self.n_input_features,
                )
            else:
                var n_base = self.n_columns - n_comb
                var base_one_hot = List[Bool]()
                # driver-loop: over the base model columns (their one-hot flags)
                for c in range(min(n_base, len(self.tm.one_hot))):  # small-loop(n_base: model columns): packs the one-hot flags once per model
                    base_one_hot.append(self.tm.one_hot[c])
                self.ctr = ResidentCtrPlan(
                    self.ctx, self.tm.ctr_tables, tensor_tables, n_base,
                    base_one_hot, self.n_input_features,
                )
                self.comb = ResidentCombinationPlan(
                    self.ctx, self.tm.combination_ctrs, self.n_columns,
                    self.n_input_features,
                )
        self._prepare_workspace(n_rows)
        try:
            if self.comb:
                enqueue_resident_ctr_expand(
                    self.ctx, self.ctr.value(), x, n_rows, row_major,
                    self.d_borders, self.d_raw.value(), read_bad=False,
                )
                enqueue_combination_columns_resident(
                    self.ctx, self.comb.value(), self.ctr.value(), n_rows,
                    row_major, self.d_raw.value(),
                )
            else:
                enqueue_resident_ctr_expand(
                    self.ctx, self.ctr.value(), x, n_rows, row_major,
                    self.d_borders, self.d_raw.value(),
                )
            self.ctx.synchronize()
        except e:
            self.ctx.synchronize()
            raise e
        resident_ctr_raise_if_bad(self.ctr.value(), x, n_rows, row_major)
        return self._predict_device(
            x, n_rows, False, out_f32, out_f64, out_i64, mode,
            input_on_device=True,
        )


struct GbdtModelRegistry(Defaultable, Movable):
    var entries: Dict[Int, ResidentGbdtModel]
    var next_id: Int

    def __init__(out self):
        self.entries = Dict[Int, ResidentGbdtModel]()
        self.next_id = 1


# V2 / 2 (lane w707b, 2026-12-22): the model an entry holds gained `bias_rest` (gbdt/models/oblivious_model.mojo
# TAdditiveModel: each further output column's own starting point); the names and the version argument moved together.
# V3 / 3 (audit w1067a, 2026-12-28): the model an entry holds gained `notices` (gbdt/models/trained_model.mojo
# TrainedModel: the words a scorer of early stopping leaves, lane w1068); the names and the version moved together.
comptime GBDT_MODEL_REGISTRY = SharedSlot[GbdtModelRegistry, ("MojolearnGbdtResidentModelIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnGbdtResidentModelFastV3"), 3]


def gbdt_resident_prepare(text: String) raises -> Int:
    """Parse, pack and upload once; the handle every later call names."""
    var state = GBDT_MODEL_REGISTRY.get_or_create_ptr()
    var entry = ResidentGbdtModel(text)
    if state[].next_id == 9223372036854775807:
        raise Error("resident GBDT model handle space exhausted")
    var handle = state[].next_id
    state[].next_id += 1
    state[].entries[handle] = entry^
    return handle


def gbdt_resident_release(handle: Int) raises:
    """Drop the device copy; a released handle is refused by every later
    call."""
    var state = GBDT_MODEL_REGISTRY.get_or_create_ptr()
    if handle not in state[].entries:
        raise Error("unknown or released resident GBDT model handle")
    var released = state[].entries.pop(handle)
    _ = released^


def gbdt_resident_info(handle: Int) raises -> List[Int]:
    """`[approx_dim, n_input_features, workspace_rows, oblivious, n_trees]`
    of a live handle, for the wrapper and the harness."""
    var state = GBDT_MODEL_REGISTRY.get_or_create_ptr()
    if handle not in state[].entries:
        raise Error("unknown or released resident GBDT model handle")
    ref entry = state[].entries[handle]
    var out = List[Int]()
    out.append(entry.approx_dim)
    out.append(entry.n_input_features)
    out.append(entry.workspace_rows)
    out.append(1 if entry.oblivious else 0)
    out.append(entry.tm.model.size())
    return out^


def gbdt_resident_predict(
    handle: Int,
    x: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    out_f32: MutPointer[Float32, MutUntrackedOrigin],
    out_f64: MutPointer[Float64, MutUntrackedOrigin],
    out_i64: MutPointer[Int64, MutUntrackedOrigin],
    mode: Int,
    row_major: Bool = False,
    start: Int = 0,
) raises -> Int:
    """`ResidentGbdtModel.predict_into` over the handle's model. Returns
    the width written per row."""
    var state = GBDT_MODEL_REGISTRY.get_or_create_ptr()
    if handle not in state[].entries:
        raise Error("unknown or released resident GBDT model handle")
    return state[].entries[handle].predict_into(
        x, n_rows, out_f32, out_f64, out_i64, mode, row_major, start
    )


def gbdt_resident_oob(
    handle: Int, x: MutPointer[Float32, MutUntrackedOrigin], n_rows: Int, y: Int, w: Int, start: Int, n_stages: Int,
    class_stages: Bool, seed: UInt64, loss: Int, subsample: Float32, alpha: UInt64, dst: Int,
) raises -> Int:
    """`ResidentGbdtModel.oob_curve` of the handle's model; the float64 words
    written."""
    var state = GBDT_MODEL_REGISTRY.get_or_create_ptr()
    if handle not in state[].entries:
        raise Error("unknown or released resident GBDT model handle")
    state[].entries[handle].oob_curve(
        x, n_rows, y, w, start, n_stages, class_stages, seed, loss, subsample, alpha, dst
    )
    return n_stages + 1
