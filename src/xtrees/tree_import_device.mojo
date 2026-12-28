# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Imported tree models on the GPU (lane gbdt-import-1): the units of
xtrees/tree_import_units.mojo, one thread per unit, each stage one launch on
one stream. The load parses on the host (serial by nature,
xtrees/tree_import.mojo) and uploads the forest ONCE; a prediction uploads X,
runs the margin launch (row x output) and the transform launch (row), or the
leaf launch (row x tree), and copies the result back once. No host step
between the launches; the only synchronize is the result's copy.

MODULE STATE: the registry `_IMPORT_DEVICE` (a SharedSlot: device copies of
the loaded forests under monotonic handles) and the process-lifetime
DeviceContext `X_TREES_IMPORT_CONTEXT` (a SharedSlot, the shap_device
pattern: one context per process). Only this image writes them; the host
image (xtrees/tree_import_host.mojo) keeps its own registry under another
name, and a handle is only ever passed back to the table that returned it,
so the two copies never meet.

THE REGISTRY LOCK (lane lock-device, 2026-12-09; core/registry_lock.mojo): `_IMPORT_DEVICE` has its own lock, held for
ONE registry step (an insert, a pop, the copy of a lease); the parse, the upload, the launches, the synchronizes and the
device frees run outside it, on the lease (an ArcPointer copy of the entry). The context is published once and used
only under the device-work lock (the member's `member_call` holds it on a GPU route; the TreeExplainer member's too)."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.registry_lock import RegistryLock, RegistryHold
from std.memory import ArcPointer, bitcast
from xtrees.catboost_predict import U64P, catboost_margin_unit, catboost_leaf_unit
from core.fold_x_device import fold_x_emit, fold_x_fill
from xtrees.catboost_features_device import CatBoostDeviceFeatures
from core.shared_slot import shared_slot_published, shared_slot_publish, SHARED_SLOT_PUBLISHED
from xtrees.tree_import import ImportedForest, imported_forest_read, IMP_OBJ_IDENTITY, IMP_OBJ_ARGMAX, IMP_FORMAT_LIGHTGBM, IMP_FORMAT_CATBOOST
from xtrees.tree_import_units import F32P, I32P, U32P, imp_margin_unit, imp_margin_ff_unit, imp_margin_ff_linear_unit, imp_transform_unit, imp_leaf_unit
from xtrees.tree_import import flat_forest_load
from xtrees.tree_import_units import imp_linear_unit, imp_linear_contrib_unit
from xtrees.tree_import_kinds import (
    IMP_KIND_MARGIN, IMP_KIND_OUTPUT, IMP_KIND_LEAF, IMP_KIND_CONTRIB, IMP_KIND_INTERACTION, imp_check_range,
    imp_check_linear,
)

comptime TPB = 128


struct _ImportContext(Defaultable, Movable):
    var ctx: Optional[DeviceContext]
    var ctx_lock: List[Int64]

    def __init__(out self):
        self.ctx = Optional[DeviceContext]()
        # word 1: the published word (core/shared_slot.mojo THE PUBLISHED WORD; a layout extension, lane concurrency)
        self.ctx_lock = List[Int64](length=SHARED_SLOT_PUBLISHED + 1, fill=Int64(0))


# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
comptime _CTX_NAME = "MojolearnXTreesImportContextIdenticalV2" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXTreesImportContextFastV2"
comptime X_TREES_IMPORT_CONTEXT = SharedSlot[_ImportContext, _CTX_NAME, 2]


def _ctx() raises -> DeviceContext:
    var slot = X_TREES_IMPORT_CONTEXT.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].ctx_lock.unsafe_ptr())
    # lane concurrency: lock-free after the first creation (was the slot's spin lock on every call)
    if shared_slot_published(word, len(slot[].ctx_lock)):
        return slot[].ctx.value().copy()
    shared_slot_lock(word)
    try:
        if not slot[].ctx:
            slot[].ctx = DeviceContext()
        shared_slot_publish(word, len(slot[].ctx_lock))
        return slot[].ctx.value().copy()
    finally:
        shared_slot_unlock(word)


from core.launch_words import launch_tid as _uid


def _grid(units: Int) -> Int:
    return (units + TPB - 1) // TPB


def margin_kernel(units: Int32, d: Int32, k: Int32, t0: Int32, t1: Int32, avg: Float32, x: F32P, missing: Float32,
                  missing_set: Int32, base: F32P, tgroup: I32P, tweight: F32P, off: I32P, feat: I32P, thr: F32P,
                  left: I32P, right: I32P, flags: I32P, value: F32P, cat_off: I32P, cat_len: I32P, cats: U32P,
                  margin: F32P):
    var u = _uid()
    if u < Int(units):
        imp_margin_unit(u, Int(d), Int(k), Int(t0), Int(t1), avg, x, missing, missing_set != 0, base, tgroup,
                        tweight, off, feat, thr, left, right, flags, value, cat_off, cat_len, cats, margin)


def margin_ff_kernel(units: Int32, d: Int32, k: Int32, t0: Int32, t1: Int32, avg: Float32, x: F32P, base: F32P,
                     tgroup: I32P, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P,
                     value: F32P, value_lo: F32P, cat_off: I32P, cat_len: I32P, cats: U32P, margin: F32P):
    """LightGBM's margins as float-float sums (lane shap-interact-1)."""
    var u = _uid()
    if u < Int(units):
        imp_margin_ff_unit(u, Int(d), Int(k), Int(t0), Int(t1), avg, x, base, tgroup, off, feat, thr, left, right,
                           flags, value, value_lo, cat_off, cat_len, cats, margin)


def margin_ff_linear_kernel(units: Int32, d: Int32, k: Int32, t0: Int32, t1: Int32, avg: Float32, x: F32P,
                            base: F32P, tgroup: I32P, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P,
                            flags: I32P, value: F32P, value_lo: F32P, cat_off: I32P, cat_len: I32P, cats: U32P,
                            lin_off: I32P, lin_len: I32P, lin_feat: I32P, lin_hi: F32P, lin_lo: F32P, margin: F32P):
    """LightGBM linear trees' margins (lane gbdt-gaps-1)."""
    var u = _uid()
    if u < Int(units):
        imp_margin_ff_linear_unit(u, Int(d), Int(k), Int(t0), Int(t1), avg, x, base, tgroup, off, feat, thr, left,
                                  right, flags, value, value_lo, cat_off, cat_len, cats, lin_off, lin_len, lin_feat,
                                  lin_hi, lin_lo, margin)


def transform_kernel(units: Int32, k: Int32, objective: Int32, scale: Float32, margin: F32P, dst: F32P):
    var r = _uid()
    if r < Int(units):
        imp_transform_unit(r, Int(k), Int(objective), scale, margin, dst)


def leaf_kernel(units: Int32, d: Int32, nt: Int32, t0: Int32, x: F32P, missing: Float32, missing_set: Int32,
                off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P, leaf_id: I32P,
                cat_off: I32P, cat_len: I32P, cats: U32P, dst: I32P):
    var u = _uid()
    if u < Int(units):
        imp_leaf_unit(u, Int(d), Int(nt), Int(t0), x, missing, missing_set != 0, off, feat, thr, left, right, flags,
                      leaf_id, cat_off, cat_len, cats, dst)


def step_leaf_kernel(units: Int32, d: Int32, count: Int32, step: Int32, t0: Int32, x: F32P, missing: Float32,
                     missing_set: Int32, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P,
                     leaf_id: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, dst: I32P):
    """`leaf_kernel` of a model that holds each tree of its file `step` times (lane w1060)."""
    var u = _uid()
    if u < Int(units):
        imp_leaf_unit[True](u, Int(d), Int(count), Int(t0), x, missing, missing_set != 0, off, feat, thr, left, right,
                            flags, leaf_id, cat_off, cat_len, cats, dst, Int(step))


# lane w1060: XGBoost's linear booster, one thread a (row, output), or a cell of its contributions
def linear_kernel(units: Int64, d: Int32, nf: Int32, k: Int32, x: F32P, missing: Float32, missing_set: Int32,
                  coef: F32P, base: F32P, margin: F32P):
    var u = _uid()
    if u < Int(units):
        imp_linear_unit(u, Int(d), Int(nf), Int(k), x, missing, missing_set != 0, coef, base, margin)


def linear_contrib_kernel(units: Int64, d: Int32, nf: Int32, k: Int32, inter: Int32, x: F32P, missing: Float32,
                          missing_set: Int32, coef: F32P, base: F32P, dst: F32P):
    var u = _uid()
    if u < Int(units):
        imp_linear_contrib_unit(u, Int(d), Int(nf), Int(k), inter != 0, x, missing, missing_set != 0, coef, base, dst)


def _up_i32(ctx: DeviceContext, src: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var n = len(src)
    var b = ctx.enqueue_create_buffer[DType.int32](n if n > 0 else 1)
    if n > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=I32P(unsafe_from_address=Int(src.unsafe_ptr())))
    return b^


def _up_f32(ctx: DeviceContext, src: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var n = len(src)
    var b = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
    if n > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=F32P(unsafe_from_address=Int(src.unsafe_ptr())))
    return b^


def _up_u32(ctx: DeviceContext, src: List[UInt32]) raises -> DeviceBuffer[DType.uint32]:
    var n = len(src)
    var b = ctx.enqueue_create_buffer[DType.uint32](n if n > 0 else 1)
    if n > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=U32P(unsafe_from_address=Int(src.unsafe_ptr())))
    return b^


def _catboost_margin_kernel(units: Int32, d: Int32, k: Int32, t0: Int32, t1: Int32, x: F32P, off: I32P,
                            feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P, leaves: U64P,
                            scale: UInt64, bias: U64P, dst: F32P):
    var u = _uid()
    if u < Int(units):
        catboost_margin_unit(u, Int(d), Int(k), Int(t0), Int(t1), x, off, feat, thr, left, right, flags,
                             leaves, scale, bias, dst)


def _catboost_leaf_kernel(units: Int32, d: Int32, count: Int32, t0: Int32, k: Int32, x: F32P, off: I32P,
                          feat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P, leaf_id: I32P, dst: I32P):
    var u = _uid()
    if u < Int(units):
        catboost_leaf_unit(u, Int(d), Int(count), Int(t0), Int(k), x, off, feat, thr, left, right, flags, leaf_id, dst)


struct _CatBoostDevice(Movable):
    var features: CatBoostDeviceFeatures
    var width: Int
    var leaves: DeviceBuffer[DType.uint64]
    var scale: UInt64
    var bias: DeviceBuffer[DType.uint64]

    def __init__(out self, ctx: DeviceContext, f: ImportedForest) raises:
        self.features = CatBoostDeviceFeatures(ctx, f.catboost_features)
        self.width = f.prediction_width()
        self.scale = bitcast[DType.uint64](f.catboost_scale)
        self.leaves = ctx.enqueue_create_buffer[DType.uint64](len(f.catboost_leaf_bits))
        self.bias = ctx.enqueue_create_buffer[DType.uint64](len(f.catboost_bias))
        ctx.enqueue_copy(dst_buf=self.leaves, src_ptr=U64P(unsafe_from_address=Int(f.catboost_leaf_bits.unsafe_ptr())))
        ctx.enqueue_copy(dst_buf=self.bias, src_ptr=U64P(unsafe_from_address=Int(f.catboost_bias.unsafe_ptr())))


struct _DeviceForest(Movable):
    var id: Int
    var n_trees: Int
    var n_features: Int
    var n_groups: Int
    var per_iter: Int
    var objective: Int
    var scale: Float32
    var average: Bool
    var objective_name: String
    var base: DeviceBuffer[DType.float32]
    var off: DeviceBuffer[DType.int32]
    var tgroup: DeviceBuffer[DType.int32]
    var tweight: DeviceBuffer[DType.float32]
    var feat: DeviceBuffer[DType.int32]
    var thr: DeviceBuffer[DType.float32]
    var left: DeviceBuffer[DType.int32]
    var right: DeviceBuffer[DType.int32]
    var flags: DeviceBuffer[DType.int32]
    var value: DeviceBuffer[DType.float32]
    var leaf_id: DeviceBuffer[DType.int32]
    var cat_off: DeviceBuffer[DType.int32]
    var cat_len: DeviceBuffer[DType.int32]
    var cats: DeviceBuffer[DType.uint32]
    #: lane shap-interact-1: the format (LightGBM margins sum float-float
    #: pairs), LightGBM's low leaf parts, and the node covers kept on the host
    #: for TreeExplainer's prepare (moved from the parsed forest, not copied)
    var format: Int
    var n_nodes: Int
    var value_lo: DeviceBuffer[DType.float32]
    var cover: List[Float32]
    #: lane gbdt-gaps-1: LightGBM linear trees (one-word buffers for every other model), and the feature names
    #: and class count kept on the host
    var linear: Bool
    var lin_off: DeviceBuffer[DType.int32]
    var lin_len: DeviceBuffer[DType.int32]
    var lin_feat: DeviceBuffer[DType.int32]
    var lin_hi: DeviceBuffer[DType.float32]
    var lin_lo: DeviceBuffer[DType.float32]
    var feature_names: List[String]
    #: lane shap-gbdt-1: a GradientBoosting forest's NaN-refused features, kept on the host (empty for every
    #: imported model); TreeExplainer's prepare uploads them once per explainer
    var nan_refuse: List[Int32]
    var catboost: Optional[_CatBoostDevice]
    #: lane cxb-catboost: the stored class labels and their text flag, kept on the host (xtrees/tree_import.mojo
    #: `ImportedForest.class_labels`)
    var class_labels: List[Int64]
    var class_labels_text: Bool
    var class_label_texts: List[String]
    #: lane cxc-catboost: TreeSHAP's split identities and combination-class tables of a CatBoost model with one-hot
    #: or CTR splits (xtrees/tree_import.mojo `ImportedForest.shap_feat`; one-word buffers for every other model),
    #: uploaded with the forest; the class count and the refusal kept on the host
    var shap_feat: DeviceBuffer[DType.int32]
    var shap_cls_off: DeviceBuffer[DType.int32]
    var shap_feat_off: DeviceBuffer[DType.int32]
    var shap_feat_cls: DeviceBuffer[DType.int32]
    var shap_classes: Int
    var shap_refusal: String
    #: lane w1060: the copies of each tree of the file, and XGBoost's linear booster with its weights (one word for
    #: every other model)
    var leaf_step: Int
    var gblinear: Bool
    var coef: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, id: Int, f: ImportedForest) raises:
        """Uploads every array of `f` (enqueued; the caller synchronizes
        before `f` is freed)."""
        self.id = id
        self.n_trees = f.n_trees()
        self.n_features = f.n_features
        self.n_groups = f.n_groups
        self.per_iter = f.per_iter
        self.objective = f.objective
        self.scale = f.scale
        self.average = f.average
        self.objective_name = f.objective_name
        self.base = _up_f32(ctx, f.base)
        self.off = _up_i32(ctx, f.tree_off)
        self.tgroup = _up_i32(ctx, f.tree_group)
        self.tweight = _up_f32(ctx, f.tree_weight)
        self.feat = _up_i32(ctx, f.feat)
        self.thr = _up_f32(ctx, f.thr)
        self.left = _up_i32(ctx, f.left)
        self.right = _up_i32(ctx, f.right)
        self.flags = _up_i32(ctx, f.flags)
        self.value = _up_f32(ctx, f.value)
        self.leaf_id = _up_i32(ctx, f.leaf_id)
        self.cat_off = _up_i32(ctx, f.cat_off)
        self.cat_len = _up_i32(ctx, f.cat_len)
        self.cats = _up_u32(ctx, f.cats)
        self.catboost = None
        if f.format == IMP_FORMAT_CATBOOST:
            self.catboost = _CatBoostDevice(ctx, f)
        self.format = f.format
        self.n_nodes = f.n_nodes()
        self.value_lo = _up_f32(ctx, f.value_lo)
        self.cover = List[Float32]()
        self.linear = f.linear
        self.lin_off = _up_i32(ctx, f.lin_off)
        self.lin_len = _up_i32(ctx, f.lin_len)
        self.lin_feat = _up_i32(ctx, f.lin_feat)
        self.lin_hi = _up_f32(ctx, f.lin_hi)
        self.lin_lo = _up_f32(ctx, f.lin_lo)
        self.feature_names = f.feature_names.copy()
        self.nan_refuse = f.nan_refuse.copy()
        self.class_labels = f.class_labels.copy()
        self.class_labels_text = f.class_labels_text
        self.class_label_texts = f.class_label_texts.copy()
        self.shap_feat = _up_i32(ctx, f.shap_feat)
        self.shap_cls_off = _up_i32(ctx, f.shap_cls_off)
        self.shap_feat_off = _up_i32(ctx, f.shap_feat_off)
        self.shap_feat_cls = _up_i32(ctx, f.shap_feat_cls)
        self.shap_classes = f.shap_classes
        self.shap_refusal = f.shap_refusal
        self.leaf_step = f.leaf_step
        self.gblinear = f.gblinear
        self.coef = _up_f32(ctx, f.coef)


struct _ImportDeviceRegistry(Defaultable, Movable):
    var lock: RegistryLock
    var entries: Dict[Int, ArcPointer[_DeviceForest]]
    var next_id: Int

    def __init__(out self):
        self.lock = RegistryLock()
        self.entries = Dict[Int, ArcPointer[_DeviceForest]]()
        self.next_id = 1


# V3 adds the CatBoost device tables (`_DeviceForest.catboost`) and the stored class labels (lane cxb-catboost) to
# each entry; V4 (lane cxc-catboost) TreeSHAP's split identities and class tables. Name and version move together.
# V5 (lane w1060): the copies of a tree and the linear booster's weights.
# Recorded as V2 in tools/ops/hand_numbers_slots.tsv until `check_hand_numbers.py --record-slots` rewrites the row
# from this layout.
comptime _IMPORT_DEVICE = SharedSlot[_ImportDeviceRegistry, "MojolearnTreesImportDeviceV5", 5]


def import_device_lease(handle: Int) raises -> ArcPointer[_DeviceForest]:
    """One locked step: a counted copy of `handle`'s device forest (the caller launches on it outside the lock and
    names it again after its last synchronize)."""
    var state = _IMPORT_DEVICE.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if handle not in state[].entries:
        hold.give()
        raise Error("unknown or released imported tree model handle")
    var lease = state[].entries[handle].copy()
    hold.give()
    return lease^


def import_load(source: String, is_path: Bool, format: Int, meta_out: Int) raises -> Int:
    """Parse the model on the host, upload it once, keep it under a new
    handle, write its meta words."""
    return import_keep(imported_forest_read(source, is_path, format), meta_out)


def import_flat(forest: List[Int], scales: Int, cover: Int, base: Int, n_trees: Int, n_nodes: Int, k: Int, d: Int,
                meta_out: Int) raises -> Int:
    """xtrees/tree_import_host.mojo `import_flat` on the device."""
    return import_keep(flat_forest_load(forest, scales, cover, base, n_trees, n_nodes, k, d), meta_out)


def import_keep(var f: ImportedForest, meta_out: Int) raises -> Int:
    """Upload a parsed forest once and keep it under a new handle; its meta words to meta_out."""
    f.meta_words(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=meta_out))
    var ctx = _ctx()
    # the id is written in the registry step below (the upload runs outside the lock)
    var fo = _DeviceForest(ctx, 0, f)
    # the uploads read `f`'s lists: finish them before `f` is freed
    ctx.synchronize()
    swap(fo.cover, f.cover)
    _ = f^
    var lease = ArcPointer[_DeviceForest](fo^)
    var state = _IMPORT_DEVICE.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if state[].next_id == 9223372036854775807:
        hold.give()
        raise Error("imported tree model handle space exhausted")
    var handle = state[].next_id
    state[].next_id += 1
    lease[].id = handle
    state[].entries[handle] = lease^
    hold.give()
    return handle


def import_objective(handle: Int) raises -> String:
    var lease = import_device_lease(handle)
    var name = lease[].objective_name
    _ = lease^
    return name^


def import_feature_names(handle: Int) raises -> List[String]:
    """The feature names the model file stores (lane gbdt-gaps-1); empty when it stores none."""
    var lease = import_device_lease(handle)
    var names = lease[].feature_names.copy()
    _ = lease^
    return names^


def import_class_labels(handle: Int, mut text: Bool) raises -> List[Int64]:
    """xtrees/tree_import_host.mojo `import_class_labels` (lane cxb-catboost)."""
    var lease = import_device_lease(handle)
    var labels = lease[].class_labels.copy()
    text = lease[].class_labels_text
    _ = lease^
    return labels^


def import_class_label_texts(handle: Int) raises -> List[String]:
    """xtrees/tree_import_host.mojo `import_class_label_texts` (lane cxc-catboost)."""
    var lease = import_device_lease(handle)
    var texts = lease[].class_label_texts.copy()
    _ = lease^
    return texts^


def import_release(handle: Int) raises:
    var state = _IMPORT_DEVICE.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if handle not in state[].entries:
        hold.give()
        raise Error("unknown or released imported tree model handle")
    var released = state[].entries.pop(handle)
    hold.give()
    # outside the registry step: the pending work finishes, then the last lease frees the buffers
    _ctx().synchronize()
    _ = released^


struct _CatBoostScores(Movable):
    """The device buffers of one enqueued CatBoost scoring: `res` holds the result's 4-byte words (int32 leaf ids
    for IMP_KIND_LEAF, else margins or outputs); `margin` keeps the transform's input alive until the copy-out's
    synchronize (Mojo part 6: a buffer a queued launch reads is named after it)."""
    var res: DeviceBuffer[DType.float32]
    var margin: Optional[DeviceBuffer[DType.float32]]

    def __init__(out self, var res: DeviceBuffer[DType.float32], var margin: Optional[DeviceBuffer[DType.float32]]):
        self.res = res^
        self.margin = margin^


def _catboost_enqueue_scores(ctx: DeviceContext, mut fo: _DeviceForest, x: F32P, n: Int, d: Int, kind: Int,
                             t0: Int, t1: Int) raises -> _CatBoostScores:
    """Enqueues the CatBoost scoring launches. Nothing is copied or synchronized here: the caller issues the one
    copy-out (`_catboost_copy_out`), so a category batch can read its status before the caller's output is
    written. The launches, buffers and arithmetic are those of the former single function."""
    ref cb = fo.catboost.value()
    var k = fo.n_groups
    if kind == IMP_KIND_LEAF:
        var count = (t1 - t0) // k
        var dl = ctx.enqueue_create_buffer[DType.float32](n * count)  # int32 leaf ids, copied out as 4-byte words
        var dl_ptr = dl.unsafe_ptr().unsafe_bitcast[Int32]()
        ctx.enqueue_function[_catboost_leaf_kernel](
            Int32(n * count), Int32(d), Int32(count), Int32(t0), Int32(k), x, fo.off.unsafe_ptr(),
            fo.feat.unsafe_ptr(), fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(), fo.right.unsafe_ptr(),
            fo.flags.unsafe_ptr(), fo.leaf_id.unsafe_ptr(), dl_ptr, grid_dim=_grid(n * count), block_dim=TPB)
        return _CatBoostScores(dl^, Optional[DeviceBuffer[DType.float32]]())
    var dm = ctx.enqueue_create_buffer[DType.float32](n * k)
    ctx.enqueue_function[_catboost_margin_kernel](
        Int32(n * k), Int32(d), Int32(k), Int32(t0), Int32(t1), x, fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(),
        fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(), fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(),
        cb.leaves.unsafe_ptr(), cb.scale, cb.bias.unsafe_ptr(), dm.unsafe_ptr(), grid_dim=_grid(n * k), block_dim=TPB)
    if kind == IMP_KIND_MARGIN or fo.objective == IMP_OBJ_IDENTITY:
        return _CatBoostScores(dm^, Optional[DeviceBuffer[DType.float32]]())
    var width = 1 if fo.objective == IMP_OBJ_ARGMAX else k
    var output = ctx.enqueue_create_buffer[DType.float32](n * width)
    ctx.enqueue_function[transform_kernel](
        Int32(n), Int32(k), Int32(fo.objective), fo.scale, dm.unsafe_ptr(), output.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=TPB)
    return _CatBoostScores(output^, Optional[DeviceBuffer[DType.float32]](dm^))


def _catboost_copy_out(ctx: DeviceContext, var scores: _CatBoostScores, dst_addr: Int) raises:
    """The one copy of a CatBoost result into the caller's output and the one synchronize of the call. The output (here
    and in `_predict_on`) is a host address, or a hand-off slot a negative one names (lane w1041; core/member_abi.mojo
    MEMBER_DEVICE_DST_PREDICT): the copy is then device to device (core/fold_x_device.mojo `fold_x_emit`)."""
    fold_x_emit(ctx, scores.res, dst_addr, len(scores.res))
    _ = scores^


def import_predict(handle: Int, x_addr: Int, dst_addr: Int, n: Int, d: Int, kind: Int, t0: Int, t1: Int,
                   missing: Float32, missing_set: Bool, keys_addr: Int = 0, info_addr: Int = 0, keyed: Int = 0) raises:
    """xtrees/tree_import_host.mojo `import_predict` on the device: the same
    units, the same outputs."""
    var lease = import_device_lease(handle)
    _predict_on(lease[], x_addr, dst_addr, n, d, kind, t0, t1, missing, missing_set, keys_addr, info_addr, keyed)
    _ = lease^  # the buffers live through the launches and the result's copy


def _linear_on(mut fo: _DeviceForest, x_addr: Int, dst_addr: Int, n: Int, d: Int, kind: Int, missing: Float32,
               missing_set: Bool) raises:
    """xtrees/tree_import_host.mojo `_linear_on` on the device: one upload of X, one launch (two with a transform), one
    copy back."""
    imp_check_linear(fo.n_features, n, d, kind)
    if n == 0:
        return
    var ctx = _ctx()
    var dx = ctx.enqueue_create_buffer[DType.float32](n * d)
    fold_x_fill(ctx, dx, x_addr, n * d)  # host rows, or a hand-off slot
    var ms = Int32(1) if missing_set else Int32(0)
    var nf = fo.n_features
    var k = fo.n_groups
    var contribs = kind == IMP_KIND_CONTRIB or kind == IMP_KIND_INTERACTION
    var units = n * k
    if contribs:
        units *= (nf + 1) * ((nf + 1) if kind == IMP_KIND_INTERACTION else 1)
    var dm = ctx.enqueue_create_buffer[DType.float32](units)
    if contribs:
        ctx.enqueue_function[linear_contrib_kernel](
            Int64(units), Int32(d), Int32(nf), Int32(k), Int32(1) if kind == IMP_KIND_INTERACTION else Int32(0),
            dx.unsafe_ptr(), missing, ms, fo.coef.unsafe_ptr(), fo.base.unsafe_ptr(), dm.unsafe_ptr(),
            grid_dim=_grid(units), block_dim=TPB)
    else:
        ctx.enqueue_function[linear_kernel](
            Int64(units), Int32(d), Int32(nf), Int32(k), dx.unsafe_ptr(), missing, ms, fo.coef.unsafe_ptr(),
            fo.base.unsafe_ptr(), dm.unsafe_ptr(), grid_dim=_grid(units), block_dim=TPB)
    if contribs or kind == IMP_KIND_MARGIN or fo.objective == IMP_OBJ_IDENTITY:
        fold_x_emit(ctx, dm, dst_addr, units)
        _ = dm^
        _ = dx^
        return
    var cells = n * (1 if fo.objective == IMP_OBJ_ARGMAX else k)
    var dout = ctx.enqueue_create_buffer[DType.float32](cells)
    ctx.enqueue_function[transform_kernel](
        Int32(n), Int32(k), Int32(fo.objective), fo.scale, dm.unsafe_ptr(), dout.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=TPB)
    fold_x_emit(ctx, dout, dst_addr, cells)
    _ = dout^
    _ = dm^
    _ = dx^


def _predict_on(mut fo: _DeviceForest, x_addr: Int, dst_addr: Int, n: Int, d: Int, kind: Int, t0: Int, t1: Int,
                missing: Float32, missing_set: Bool, keys_addr: Int = 0, info_addr: Int = 0, keyed: Int = 0) raises:
    if fo.gblinear:
        _linear_on(fo, x_addr, dst_addr, n, d, kind, missing, missing_set)
        return
    imp_check_range(fo.n_trees, fo.per_iter, fo.n_features, n, d, kind, t0, t1)
    if n == 0:
        return
    var ctx = _ctx()
    if fo.catboost:
        ref cb = fo.catboost.value()
        if cb.width != fo.n_features or keyed:
            var batch = cb.features.project(ctx, x_addr, n, d, keys_addr, info_addr, keyed)
            var width = cb.width
            if batch.hashes:
                # Cost per kind of batch (lane cxe-catboost removed the stream event of lane cxd, reading that Mojo's
                # DeviceContext had no create_event. CORRECTED by lane w687, 2026-12-23: max 26.7.0 has
                # DeviceContext.create_event(), DeviceContext.stream(), DeviceStream.record_event / enqueue_wait_for
                # and create_external_stream; only stream() and external streams raise on Metal,
                # gbdt/gpu_lib/gpu_base.mojo:134. Whether this batch's first synchronize can become an event again on
                # CUDA / ROCm is docs/plans/OPEN_WORK_0.9.2.md's task "catboost status event", not changed here.)
                # A batch that HASHES categories: the hash and projection stage and the small status copy are
                # already enqueued (xtrees/catboost_hash_device.mojo); one synchronize, read the status; invalid
                # raises with dst untouched and nothing else enqueued; valid enqueues scoring, the ONE copy into dst
                # and the final synchronize. Old cost (lane cxd): one event wait + one copy + one synchronize; new
                # cost: two synchronizes + one copy (no pinned staging, no second copy of the result). Batches
                # without category hashes, and XGBoost / LightGBM models: one copy and one synchronize, unchanged.
                ctx.synchronize()
                batch.check_categories(cb.features.categories, n)
            _catboost_copy_out(ctx, _catboost_enqueue_scores(
                ctx, fo, batch.x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, width, kind, t0, t1), dst_addr)
            _ = batch^
        else:
            var raw = ctx.enqueue_create_buffer[DType.float32](n * d)
            fold_x_fill(ctx, raw, x_addr, n * d)  # host rows, or a hand-off slot (lane w833)
            _catboost_copy_out(ctx, _catboost_enqueue_scores(
                ctx, fo, raw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, d, kind, t0, t1), dst_addr)
            _ = raw^
        return
    var dx = ctx.enqueue_create_buffer[DType.float32](n * d)
    fold_x_fill(ctx, dx, x_addr, n * d)  # host rows, or a hand-off slot (lane w833)
    var ms = Int32(1) if missing_set else Int32(0)
    if kind == IMP_KIND_LEAF:
        var nt = (t1 - t0) // fo.leaf_step
        var dl = ctx.enqueue_create_buffer[DType.int32](n * nt)
        if fo.leaf_step > 1:
            # a tree of several outputs is held once an output: one leaf id a tree of the file
            ctx.enqueue_function[step_leaf_kernel](
                Int32(n * nt), Int32(d), Int32(nt), Int32(fo.leaf_step), Int32(t0), dx.unsafe_ptr(), missing, ms,
                fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(), fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(),
                fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(), fo.leaf_id.unsafe_ptr(), fo.cat_off.unsafe_ptr(),
                fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(), dl.unsafe_ptr(), grid_dim=_grid(n * nt), block_dim=TPB)
        else:
            ctx.enqueue_function[leaf_kernel](
                Int32(n * nt), Int32(d), Int32(nt), Int32(t0), dx.unsafe_ptr(), missing, ms, fo.off.unsafe_ptr(),
                fo.feat.unsafe_ptr(), fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(), fo.right.unsafe_ptr(),
                fo.flags.unsafe_ptr(), fo.leaf_id.unsafe_ptr(), fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(),
                fo.cats.unsafe_ptr(), dl.unsafe_ptr(), grid_dim=_grid(n * nt), block_dim=TPB)
        ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=dst_addr), src_buf=dl)
        ctx.synchronize()
        _ = dl^
        _ = dx^
        return
    var k = fo.n_groups
    var avg = Float32(0.0)
    if fo.average:
        avg = Float32((t1 - t0) // fo.per_iter)
    var dm = ctx.enqueue_create_buffer[DType.float32](n * k)
    if fo.format == IMP_FORMAT_LIGHTGBM and fo.linear:
        # lane gbdt-gaps-1: chosen once per call; a model without linear trees takes the branch below
        ctx.enqueue_function[margin_ff_linear_kernel](
            Int32(n * k), Int32(d), Int32(k), Int32(t0), Int32(t1), avg, dx.unsafe_ptr(), fo.base.unsafe_ptr(),
            fo.tgroup.unsafe_ptr(), fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(), fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(),
            fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(), fo.value.unsafe_ptr(), fo.value_lo.unsafe_ptr(),
            fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(), fo.lin_off.unsafe_ptr(),
            fo.lin_len.unsafe_ptr(), fo.lin_feat.unsafe_ptr(), fo.lin_hi.unsafe_ptr(), fo.lin_lo.unsafe_ptr(),
            dm.unsafe_ptr(), grid_dim=_grid(n * k), block_dim=TPB)
    elif fo.format == IMP_FORMAT_LIGHTGBM:
        ctx.enqueue_function[margin_ff_kernel](
            Int32(n * k), Int32(d), Int32(k), Int32(t0), Int32(t1), avg, dx.unsafe_ptr(), fo.base.unsafe_ptr(),
            fo.tgroup.unsafe_ptr(), fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(), fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(),
            fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(), fo.value.unsafe_ptr(), fo.value_lo.unsafe_ptr(),
            fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(), dm.unsafe_ptr(),
            grid_dim=_grid(n * k), block_dim=TPB)
    else:
        ctx.enqueue_function[margin_kernel](
            Int32(n * k), Int32(d), Int32(k), Int32(t0), Int32(t1), avg, dx.unsafe_ptr(), missing, ms,
            fo.base.unsafe_ptr(), fo.tgroup.unsafe_ptr(), fo.tweight.unsafe_ptr(), fo.off.unsafe_ptr(),
            fo.feat.unsafe_ptr(), fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(), fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(),
            fo.value.unsafe_ptr(), fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(),
            dm.unsafe_ptr(), grid_dim=_grid(n * k), block_dim=TPB)
    if kind == IMP_KIND_MARGIN or fo.objective == IMP_OBJ_IDENTITY:
        fold_x_emit(ctx, dm, dst_addr, n * k)
        _ = dm^
        _ = dx^
        return
    var width = 1 if fo.objective == IMP_OBJ_ARGMAX else k
    var dout = ctx.enqueue_create_buffer[DType.float32](n * width)
    ctx.enqueue_function[transform_kernel](
        Int32(n), Int32(k), Int32(fo.objective), fo.scale, dm.unsafe_ptr(), dout.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=TPB)
    # ARGMAX writes n values, every other transform n x k: `dout` is that size
    fold_x_emit(ctx, dout, dst_addr, n * width)
    _ = dout^
    _ = dm^
    _ = dx^
