# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TreeExplainer over an imported tree model on the GPU (lane shap-interact-1,
2026-11-29): the units of xtrees/shap_imported.mojo and the folds of
xtrees/shap.mojo, one thread per unit, every stage one launch on the import
image's one stream, on the forest the load uploaded
(xtrees/tree_import_device.mojo `_IMPORT_DEVICE`).

  prepare        parent+mark (node), slot (tree), depth (node); covers:
                 background counts (tree x background row) then float (node),
                 or the model's stored covers uploaded once; scale (tree),
                 expected-value share (tree), expected-value fold (output);
                 the expected value and the meta words come back once.
  values         per row chunk: the tree unit (tree x row), the group fold
                 (feature x output x row); phi comes back once.
  interactions   per row chunk: the interaction tree unit, the group fold
                 (into a device phi) and the grouped interaction fold; then
                 the diagonal; the result comes back once.

MODULE STATE: the registry `_IMPORT_SHAP_DEVICE` (a SharedSlot) of prepared
explainers (device parent, slot, cover, scale and meta buffers under
monotonic handles, each naming its model's handle in `_IMPORT_DEVICE`, looked
up at every call). Only this image writes it; the host image keeps its own
(xtrees/tree_import_shap_host.mojo) under another name, and a handle only
returns to the module that issued it. The launches use the import image's
one DeviceContext (`X_TREES_IMPORT_CONTEXT`), the one the forest lives on.

THE REGISTRY LOCK (lane lock-device, 2026-12-09; core/registry_lock.mojo): as `_IMPORT_DEVICE`, this registry has its
own lock for ONE registry step; the prepare and the runs launch on leases (ArcPointer copies of the explainer and of its
model, `import_device_lease`) outside every lock. The two registry locks are never held together."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_fill, fold_x_store_into
from core.shared_slot import SharedSlot
from core.registry_lock import RegistryLock, RegistryHold
from std.memory import ArcPointer
from xtrees.tree_import_device import import_device_lease, _DeviceForest, _ctx
from xtrees.tree_import_units import U32P, imp_missing_unit
from xtrees.tree_import import IMP_LINEAR_BOOSTER_SHAP
from xtrees.shap_imported import shap_imp_level_unit, shap_imp_mean_unit, shap_imp_saabas_unit
from xtrees.shap_imported import (
    SHAP_OUT_RAW, SHAP_OUT_LOGISTIC, shap_indep_weights, shap_imp_margin_unit, shap_imp_indep_unit,
    shap_imp_indep_factor_unit, shap_imp_indep_fold_unit, shap_imp_indep_mean_unit, shap_imp_out_mean_unit, shap_imp_two_classes_unit,
)
from xtrees.tree_import_device import _up_f32
from xtrees.shap import (
    F32P, I32P, SHAP_META_BAD, SHAP_META_DEPTH, SHAP_META_WORDS, SHAP_PATH_WIDTHS, shap_group_fold_unit,
)
from xtrees.shap_device import depth_kernel, slot_kernel, inter_fold_kernel, inter_diag_kernel, BUF_BYTES, UNITS_MAX
from xtrees.shap_device import INTER_FOLD_UNITS_MAX
from xtrees.shap_imported import (
    shap_imp_parent_unit, shap_imp_cover_unit, shap_imp_cover_f32_unit, shap_imp_scale_unit, shap_imp_ev_part_unit,
    shap_imp_ev_fold_unit, shap_imp_tree_unit, shap_imp_inter_tree_unit, shap_imp_contrib_fold_unit,
    shap_imp_inter_contrib_fold_unit, shap_imp_inter_contrib_diag_unit, shap_imp_contrib_bias_unit,
    shap_imp_class_spread_unit, shap_imp_pair_spread_unit, SHAP_IMP_RULE_SOURCE, SHAP_IMP_RULE_CATBOOST,
    SHAP_IMP_RULE_CB_SPLIT,
)
# lane shap-gbdt-1: the NaN refusal of a GradientBoosting forest, and the release of a forest the explainer loaded
from xtrees.shap_imported import SHAP_IMP_NAN_NONE, shap_imp_nan_unit, shap_imp_nan_refusal
from xtrees.tree_import_device import _up_i32, import_release
from xtrees.catboost_features_device import CatBoostProjectedBatch

comptime TPB = 128


from core.launch_words import launch_tid as _uid


def _grid(units: Int) -> Int:
    return (units + TPB - 1) // TPB


def imp_parent_kernel(units: Int32, off: I32P, n_trees: Int32, feat: I32P, left: I32P, right: I32P, d: Int32,
                      parent: I32P, mark: I32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_parent_unit(u, off, Int(n_trees), feat, left, right, Int(d), parent, mark, meta)


def imp_cover_kernel[CB: Int](units: Int32, nb: Int32, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P,
                              flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, bg: F32P, d: Int32, count: I32P,
                              meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_cover_unit[CB](u, Int(nb), off, feat, thr, left, right, flags, cat_off, cat_len, cats, bg, Int(d),
                                count, meta)


def imp_cover_f32_kernel(units: Int32, count: I32P, cover: F32P):
    var g = _uid()
    if g < Int(units):
        shap_imp_cover_f32_unit(g, count, cover)


def imp_scale_kernel(units: Int32, tweight: F32P, avg: Float32, tscale: F32P):
    var t = _uid()
    if t < Int(units):
        shap_imp_scale_unit(t, tweight, avg, tscale)


def imp_ev_part_kernel(units: Int32, off: I32P, feat: I32P, value: F32P, cover: F32P, tscale: F32P, part: F32P):
    var t = _uid()
    if t < Int(units):
        shap_imp_ev_part_unit(t, off, feat, value, cover, tscale, part)


def imp_ev_fold_kernel(units: Int32, n_trees: Int32, tgroup: I32P, base: F32P, avg: Float32, part: F32P,
                       ev: F32P):
    var j = _uid()
    if j < Int(units):
        shap_imp_ev_fold_unit(j, Int(n_trees), tgroup, base, avg, part, ev)


def imp_tree_kernel[W: Int, CB: Int](units: Int32, rows: Int32, d: Int32, xd: Int32, slots: Int32, off: I32P,
                                     feat: I32P, sfeat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P,
                                     cat_off: I32P, cat_len: I32P, cats: U32P, value: F32P, parent: I32P, cover: F32P,
                                     tscale: F32P, slot: I32P, x: F32P, r0: Int32, buf: F32P, meta: I32P):
    """d: the slot table's width; xd: x's row stride (lane cxc-catboost: the prepared width under
    SHAP_IMP_RULE_CB_SPLIT, else d)."""
    var u = _uid()
    if u < Int(units):
        shap_imp_tree_unit[W, CB](u, Int(rows), Int(d), Int(xd), Int(slots), off, feat, sfeat, thr, left, right,
                                  flags, cat_off, cat_len, cats, value, parent, cover, tscale, slot,
                                  x.unsafe_offset(Int(r0) * Int(xd)), buf, meta)


def imp_inter_tree_kernel[W: Int, CB: Int](units: Int32, rows: Int32, d: Int32, xd: Int32, slots: Int32, off: I32P,
                                           feat: I32P, sfeat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P,
                                           cat_off: I32P, cat_len: I32P, cats: U32P, value: F32P, parent: I32P,
                                           cover: F32P, tscale: F32P, slot: I32P, x: F32P, r0: Int32, vbuf: F32P,
                                           ibuf: F32P, meta: I32P):
    """d and xd: `imp_tree_kernel`'s."""
    var u = _uid()
    if u < Int(units):
        shap_imp_inter_tree_unit[W, CB](u, Int(rows), Int(d), Int(xd), Int(slots), off, feat, sfeat, thr, left, right,
                                        flags, cat_off, cat_len, cats, value, parent, cover, tscale, slot,
                                        x.unsafe_offset(Int(r0) * Int(xd)), vbuf, ibuf, meta)


def imp_pair_spread_kernel(units: Int32, r0: Int32, d: Int32, k: Int32, nc: Int32, own: Int32, feat_off: I32P,
                           feat_cls: I32P, cls_off: I32P, psi: F32P, dst: F32P):
    """Lane w1060: one thread per (chunk row, column, column, output), `shap_imp_pair_spread_unit`."""
    var u = _uid()
    if u < Int(units):
        shap_imp_pair_spread_unit(u, Int(r0), Int(d), Int(k), Int(nc), own != 0, feat_off, feat_cls, cls_off, psi, dst)


# lane w1060: Saabas' approximation and an extra missing value
def imp_level_kernel(units: Int32, off: I32P, n_trees: Int32, parent: I32P, level: I32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_level_unit(u, off, Int(n_trees), parent, level)


def imp_mean_kernel(units: Int32, at: Int32, off: I32P, n_trees: Int32, feat: I32P, left: I32P, right: I32P,
                    value: F32P, cover: F32P, level: I32P, mean: F32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_mean_unit(u, Int(at), off, Int(n_trees), feat, left, right, value, cover, level, mean)


def imp_saabas_kernel[CB: Int](units: Int32, rows: Int32, d: Int32, xd: Int32, slots: Int32, off: I32P, feat: I32P,
                               sfeat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P, cat_off: I32P,
                               cat_len: I32P, cats: U32P, tscale: F32P, slot: I32P, x: F32P, r0: Int32, mean: F32P,
                               buf: F32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_saabas_unit[CB](u, Int(rows), Int(d), Int(xd), Int(slots), off, feat, sfeat, thr, left, right, flags,
                                 cat_off, cat_len, cats, tscale, slot, x.unsafe_offset(Int(r0) * Int(xd)), mean, buf,
                                 meta)


def imp_missing_kernel(units: Int64, missing: Float32, x: F32P):
    var u = _uid()
    if u < Int(units):
        imp_missing_unit(u, missing, x)


def imp_class_spread_kernel(units: Int32, d: Int32, k: Int32, nc: Int32, own: Int32, feat_off: I32P,
                            feat_cls: I32P, cls_off: I32P, phic: F32P, dst: F32P):
    """Lane cxc-catboost: one thread per (row, input column, output), `shap_imp_class_spread_unit`."""
    var u = _uid()
    if u < Int(units):
        shap_imp_class_spread_unit(u, Int(d), Int(k), Int(nc), own != 0, feat_off, feat_cls, cls_off, phic, dst)


def imp_group_fold_kernel(units: Int32, r0: Int32, rows: Int32, n_trees: Int32, d: Int32, k: Int32, slots: Int32,
                          slot: I32P, tgroup: I32P, buf: F32P, phi: F32P):
    var u = _uid()
    if u < Int(units):
        shap_group_fold_unit(u, Int(r0), Int(rows), Int(n_trees), Int(d), Int(k), Int(slots), slot, tgroup, buf,
                             phi)


def imp_nan_kernel(units: Int32, d: Int32, x: F32P, refuse: I32P, nref: Int32, first: I32P):
    """Lane shap-gbdt-1: one thread per row (`shap_imp_nan_unit`)."""
    var r = _uid()
    if r < Int(units):
        shap_imp_nan_unit(r, Int(d), x, refuse, Int(nref), first)


# lane api-gaps-tab: the model's own contributions layout (xtrees/shap_imported.mojo `shap_imp_contrib_*`)
def imp_contrib_fold_kernel(units: Int32, r0: Int32, rows: Int32, n_trees: Int32, d: Int32, k: Int32, slots: Int32,
                            slot: I32P, tgroup: I32P, buf: F32P, dst: F32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_contrib_fold_unit(u, Int(r0), Int(rows), Int(n_trees), Int(d), Int(k), Int(slots), slot, tgroup,
                                   buf, dst)


def imp_inter_contrib_fold_kernel(units: Int32, r0: Int32, rows: Int32, n_trees: Int32, d: Int32, k: Int32,
                                  slots: Int32, slot: I32P, tgroup: I32P, ibuf: F32P, dst: F32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_inter_contrib_fold_unit(u, Int(r0), Int(rows), Int(n_trees), Int(d), Int(k), Int(slots), slot,
                                         tgroup, ibuf, dst)


def imp_inter_contrib_diag_kernel(units: Int32, d: Int32, k: Int32, phi: F32P, dst: F32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_inter_contrib_diag_unit(u, Int(d), Int(k), phi, dst)


def imp_contrib_bias_kernel(units: Int32, d: Int32, k: Int32, inter: Int32, ev: F32P, dst: F32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_contrib_bias_unit(u, Int(d), Int(k), inter != 0, ev, dst)


struct _ImpShapDevice(Movable):
    var id: Int
    var model: Int
    var d: Int
    var k: Int
    var n_trees: Int
    var n_nodes: Int
    var parent: DeviceBuffer[DType.int32]
    var slot: DeviceBuffer[DType.int32]
    var cover: DeviceBuffer[DType.float32]
    var tscale: DeviceBuffer[DType.float32]
    var meta: DeviceBuffer[DType.int32]
    #: lane shap-gbdt-1: a GradientBoosting forest's NaN-refused features,
    #: uploaded once per explainer (nref 0 and no buffer for every other model)
    var nref: Int
    var refuse: List[DeviceBuffer[DType.int32]]
    var ev: DeviceBuffer[DType.float32]  # the expected value per output (the own layout's bias cells)
    #: lane cxc-catboost: xtrees/tree_import_shap_host.mojo `_ImpShap.rule`, `.sd`, `.xd`
    var rule: Int
    var sd: Int
    var xd: Int
    #: lane w1060: `_ImpShap.t0`, `.t1`, and the deepest leaf's depth (the prepare's meta word)
    var t0: Int
    var t1: Int
    var depth: Int
    #: the interventional explainer's background rows (one buffer of nb x xd, the matrix the walks read), else none
    var bg: List[DeviceBuffer[DType.float32]]
    var nb: Int

    def __init__(out self, ctx: DeviceContext, model: Int, d: Int, k: Int, n_trees: Int, n_nodes: Int, rule: Int,
                 sd: Int, xd: Int) raises:
        self.id = 0
        self.t0 = 0
        self.t1 = n_trees
        self.depth = 0
        self.bg = List[DeviceBuffer[DType.float32]]()
        self.nb = 0
        self.model = model
        self.d = d
        self.k = k
        self.n_trees = n_trees
        self.n_nodes = n_nodes
        self.rule = rule
        self.sd = sd
        self.xd = xd
        self.parent = ctx.enqueue_create_buffer[DType.int32](n_nodes)
        self.slot = ctx.enqueue_create_buffer[DType.int32](max(n_trees * sd, 1))
        self.cover = ctx.enqueue_create_buffer[DType.float32](n_nodes)
        self.tscale = ctx.enqueue_create_buffer[DType.float32](n_trees)
        self.meta = ctx.enqueue_create_buffer[DType.int32](SHAP_META_WORDS)
        self.nref = 0
        self.refuse = List[DeviceBuffer[DType.int32]]()
        self.ev = ctx.enqueue_create_buffer[DType.float32](max(k, 1))
        enqueue_fill(ctx, self.parent, Int32(-1))
        enqueue_fill(ctx, self.slot, Int32(0))
        enqueue_fill(ctx, self.meta, Int32(0))


struct _ImpShapDeviceRegistry(Defaultable, Movable):
    var lock: RegistryLock
    var entries: Dict[Int, ArcPointer[_ImpShapDevice]]
    var next_id: Int

    def __init__(out self):
        self.lock = RegistryLock()
        self.entries = Dict[Int, ArcPointer[_ImpShapDevice]]()
        self.next_id = 1


# V2 (lane lock-device): the lock and the ArcPointer entries; V3 (lane cxc-catboost): the rule, slot width and row
# stride in each entry; V5 (lane w1060): the tree range, the depth and the background rows. Name and version move
# together.
comptime _IMPORT_SHAP_DEVICE = SharedSlot[_ImpShapDeviceRegistry, "MojolearnTreesImportShapDeviceV5", 5]


def _shap_lease(handle: Int) raises -> ArcPointer[_ImpShapDevice]:
    """One locked step: a counted copy of explainer `handle` (launched on outside the lock)."""
    var state = _IMPORT_SHAP_DEVICE.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if handle not in state[].entries:
        hold.give()
        raise Error("unknown or released TreeExplainer handle of an imported model")
    var lease = state[].entries[handle].copy()
    hold.give()
    return lease^


def _shap_pop(handle: Int) raises -> ArcPointer[_ImpShapDevice]:
    """One locked step: explainer `handle` taken out of the registry (synchronized and freed by the caller, outside
    the lock)."""
    var state = _IMPORT_SHAP_DEVICE.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if handle not in state[].entries:
        hold.give()
        raise Error("unknown or released TreeExplainer handle of an imported model")
    var released = state[].entries.pop(handle)
    hold.give()
    return released^


def _check_meta(ctx: DeviceContext, meta: DeviceBuffer[DType.int32], out_addr: Int) raises:
    """Downloads the meta words (into out_addr when nonzero; synchronizes) and
    refuses a malformed forest."""
    var h = ctx.enqueue_create_host_buffer[DType.int32](SHAP_META_WORDS)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=meta)
    ctx.synchronize()
    var bad = Int(h.unsafe_ptr()[unsafe_offset=SHAP_META_BAD])
    if bad != 0:
        raise Error("x_trees import shap: malformed tree (reason " + String(bad) + ")")
    if out_addr != 0:
        var o = I32P(unsafe_from_address=out_addr)
        for i in range(SHAP_META_WORDS):  # small-loop(three meta words)
            o[unsafe_offset=i] = h.unsafe_ptr()[unsafe_offset=i]
    _ = h^


def _nan_enqueue(ctx: DeviceContext, mut e: _ImpShapDevice, x: F32P, n: Int,
                 mut flag: List[DeviceBuffer[DType.int32]], mut host: List[HostBuffer[DType.int32]]) raises:
    """Lane shap-gbdt-1: enqueue the NaN check of the n rows of x (a
    GradientBoosting forest, e.nref > 0) and the copy of its word into
    host[0]; the caller reads it after its own synchronize. x: the matrix the
    walks read (n x e.xd), whose first columns are the input's."""
    flag.append(ctx.enqueue_create_buffer[DType.int32](1))
    enqueue_fill(ctx, flag[0], Int32(SHAP_IMP_NAN_NONE))
    ctx.enqueue_function[imp_nan_kernel](
        Int32(n), Int32(e.xd), x, e.refuse[0].unsafe_ptr(), Int32(e.nref), flag[0].unsafe_ptr(),
        grid_dim=_grid(n), block_dim=TPB)
    host.append(ctx.enqueue_create_host_buffer[DType.int32](1))
    ctx.enqueue_copy(dst_ptr=host[0].unsafe_ptr(), src_buf=flag[0])


def import_shap_prepare(model: Int, bg: Int, nb: Int, d: Int, ev_out: Int, meta_out: Int, t0: Int = 0,
                        t1: Int = -1) raises -> Int:
    """xtrees/tree_import_shap_host.mojo `import_shap_prepare` on the device."""
    var model_lease = import_device_lease(model)
    var ctx = _ctx()
    var e = _prepare_nodes(ctx, model_lease[], model, bg, nb, d, ev_out, meta_out, t0, t1)
    _ = model_lease^  # the forest's buffers live through the prepare's launches
    var lease = ArcPointer[_ImpShapDevice](e^)
    var state = _IMPORT_SHAP_DEVICE.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if state[].next_id == 9223372036854775807:
        hold.give()
        raise Error("TreeExplainer handle space exhausted")
    var handle = state[].next_id
    state[].next_id += 1
    lease[].id = handle
    state[].entries[handle] = lease^
    hold.give()
    return handle


def _prepare_nodes(ctx: DeviceContext, mut fo: _DeviceForest, model: Int, bg: Int, nb: Int, d: Int, ev_out: Int,
                   meta_out: Int, t0: Int, var t1: Int) raises -> _ImpShapDevice:
    if fo.gblinear:
        raise Error(IMP_LINEAR_BOOSTER_SHAP)
    if t1 < 0:
        t1 = fo.n_trees
    if t0 < 0 or t0 >= t1 or t1 > fo.n_trees or t0 % fo.per_iter != 0 or t1 % fo.per_iter != 0:
        raise Error("x_trees import shap: the tree range must be whole iterations inside the model")
    if d != fo.n_features:
        raise Error("ValueError: TreeExplainer: the data has " + String(d) + " features; the model reads "
                    + String(fo.n_features))
    # lane cxc-catboost: xtrees/tree_import_shap_host.mojo `_prepare_on`, the same rule choice and refusals (was,
    # lane cxb-catboost: one-hot and CTR splits refused)
    var rule = SHAP_IMP_RULE_SOURCE
    var split = False
    if fo.catboost:
        # the host's test exactly (`ImportedForest.has_cat` = prediction width > input width; was `!=` here, which
        # would take the class rule with no class tables built for a model whose prediction width is the narrower)
        split = fo.catboost.value().width > fo.n_features
        rule = SHAP_IMP_RULE_CB_SPLIT if split else SHAP_IMP_RULE_CATBOOST
    if fo.shap_refusal.byte_length() > 0:
        raise Error(fo.shap_refusal)
    if fo.linear:
        # lane gbdt-gaps-1: a linear leaf is a function of the row, not one value: TreeSHAP does not apply
        raise Error("NotImplementedError: TreeExplainer: a LightGBM model with linear trees (linear_tree=True) is"
                    " not a sum of leaf values; tree SHAP values do not apply to it")
    var nt = fo.n_trees
    var nn = fo.n_nodes
    var k = fo.n_groups
    var sd = fo.shap_classes if split else d
    var xd = fo.catboost.value().width if split else d
    var e = _ImpShapDevice(ctx, model, d, k, nt, nn, rule, sd, xd)
    e.t0 = t0
    e.t1 = t1
    if len(fo.nan_refuse) > 0:
        # lane shap-gbdt-1: a GradientBoosting forest's refused features, uploaded once per explainer
        e.nref = len(fo.nan_refuse)
        e.refuse.append(_up_i32(ctx, fo.nan_refuse))
    # the marks and slots over the split identities (the combination classes under SHAP_IMP_RULE_CB_SPLIT)
    var sfeat = I32P(unsafe_from_address=Int(fo.shap_feat.unsafe_ptr() if split else fo.feat.unsafe_ptr()))
    ctx.enqueue_function[imp_parent_kernel](
        Int32(nn), fo.off.unsafe_ptr(), Int32(nt), sfeat, fo.left.unsafe_ptr(), fo.right.unsafe_ptr(),
        Int32(sd), e.parent.unsafe_ptr(), e.slot.unsafe_ptr(), e.meta.unsafe_ptr(), grid_dim=_grid(nn), block_dim=TPB)
    ctx.enqueue_function[slot_kernel](
        Int32(nt), Int32(sd), e.slot.unsafe_ptr(), e.meta.unsafe_ptr(), grid_dim=_grid(nt), block_dim=TPB)
    ctx.enqueue_function[depth_kernel](
        Int32(nn), fo.off.unsafe_ptr(), Int32(nt), e.parent.unsafe_ptr(), e.meta.unsafe_ptr(), grid_dim=_grid(nn),
        block_dim=TPB)
    if nb > 0:
        # under SHAP_IMP_RULE_CB_SPLIT the projection uploads the background itself (was: a second, unread upload)
        var dbg = ctx.enqueue_create_buffer[DType.float32](1 if split else nb * d)
        if not split:
            ctx.enqueue_copy(dst_buf=dbg, src_ptr=F32P(unsafe_from_address=bg))
        var nanflag = List[DeviceBuffer[DType.int32]]()
        var nanhost = List[HostBuffer[DType.int32]]()
        var counts = ctx.enqueue_create_buffer[DType.int32](nn)
        enqueue_fill(ctx, counts, Int32(0))
        var cu = nt * nb
        var batches = Optional[CatBoostProjectedBatch]()
        # one origin-free pointer type for either source (the background buffer or the projected batch)
        var walk = F32P(unsafe_from_address=Int(dbg.unsafe_ptr()))
        if split:
            # the background's prepared matrix on the device (its categories as float32 codes), read by the walks;
            # an invalid category's status arrives with the synchronize below
            ref cb = fo.catboost.value()
            batches = cb.features.project(ctx, bg, nb, d, 0, 0, 0)
            walk = F32P(unsafe_from_address=Int(batches.value().x.unsafe_ptr()))
        if e.nref > 0:
            # lane shap-gbdt-1: the background rows' NaN check, read after the synchronize below
            _nan_enqueue(ctx, e, walk, nb, nanflag, nanhost)
        comptime for CB in range(3):  # SHAP_IMP_RULE_SOURCE, _CATBOOST, _CB_SPLIT; xd is d but under _CB_SPLIT
            if rule == CB:
                ctx.enqueue_function[imp_cover_kernel[CB]](
                    Int32(cu), Int32(nb), fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(), fo.thr.unsafe_ptr(),
                    fo.left.unsafe_ptr(), fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(), fo.cat_off.unsafe_ptr(),
                    fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(), walk, Int32(xd), counts.unsafe_ptr(),
                    e.meta.unsafe_ptr(), grid_dim=_grid(cu), block_dim=TPB)
        ctx.enqueue_function[imp_cover_f32_kernel](
            Int32(nn), counts.unsafe_ptr(), e.cover.unsafe_ptr(), grid_dim=_grid(nn), block_dim=TPB)
        # the copy and the kernels read dbg, counts and the prepared background: finish before they are freed
        ctx.synchronize()
        if e.nref > 0:
            shap_imp_nan_refusal(Int(nanhost[0].unsafe_ptr()[unsafe_offset=0]))
        if split:
            batches.value().check_categories(fo.catboost.value().features.categories, nb)
        _ = nanflag^
        _ = nanhost^
        _ = batches^
        _ = dbg^
        _ = counts^
    else:
        if len(fo.cover) != nn:
            raise Error("NotImplementedError: TreeExplainer: this model's file stores no node covers (XGBoost"
                        " sum_hessian, LightGBM internal_count and leaf_count, CatBoost leaf_weights); pass background data")
        ctx.enqueue_copy(dst_buf=e.cover, src_ptr=F32P(unsafe_from_address=Int(fo.cover.unsafe_ptr())))
    var avg = Float32((t1 - t0) // fo.per_iter) if fo.average else Float32(0.0)
    ctx.enqueue_function[imp_scale_kernel](
        Int32(nt), fo.tweight.unsafe_ptr(), avg, e.tscale.unsafe_ptr(), grid_dim=_grid(nt), block_dim=TPB)
    var part = ctx.enqueue_create_buffer[DType.float32](nt)
    ctx.enqueue_function[imp_ev_part_kernel](
        Int32(nt), fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(), fo.value.unsafe_ptr(), e.cover.unsafe_ptr(),
        e.tscale.unsafe_ptr(), part.unsafe_ptr(), grid_dim=_grid(nt), block_dim=TPB)
    # the expected value lands in the explainer's own buffer (kept for the bias cells; lane api-gaps-tab: it was a
    # temporary of the same size)
    ctx.enqueue_function[imp_ev_fold_kernel](
        Int32(k), Int32(t1 - t0), fo.tgroup.unsafe_ptr().unsafe_offset(t0), fo.base.unsafe_ptr(), avg,
        part.unsafe_ptr().unsafe_offset(t0), e.ev.unsafe_ptr(), grid_dim=_grid(k), block_dim=TPB)
    ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=ev_out), src_buf=e.ev)
    _check_meta(ctx, e.meta, meta_out)
    e.depth = Int(I32P(unsafe_from_address=meta_out)[unsafe_offset=SHAP_META_DEPTH])
    _ = part^
    return e^


def _run_on(ctx: DeviceContext, mut fo: _DeviceForest, mut e: _ImpShapDevice, x: Int, dst: Int, n: Int,
            slots: Int, width: Int, inter: Bool, own: Bool = False, keys_addr: Int = 0, info_addr: Int = 0,
            keyed: Int = 0, approx: Bool = False, missing_set: Bool = False, missing: Float32 = 0.0,
            limit: Int = 0) raises:
    """`approx`, `missing`, `limit` (lane w1060): xtrees/tree_import_shap_host.mojo `_run_on`'s.
    `own` (lane api-gaps-tab): the result in the model's own layout (xtrees/tree_import_shap_host.mojo
    `_run_on`), written by the layout's fold kernels on the device and downloaded once; chosen once per call.
    Lane cxc-catboost: under SHAP_IMP_RULE_CB_SPLIT the walks read the prepared matrix (the predict's projection
    kernels, keys as predict takes them), the class values fold into a device phic (n x classes x k) and one spread
    launch writes the input columns. A batch that hashes categories synchronizes once after the projection and
    reads its status before any walk is enqueued: a refused batch raises with dst untouched; a valid one pays the
    one copy into dst and the one final synchronize every rule pays (no pinned staging, no second copy)."""
    var t0 = e.t0
    var nt = (min(limit, e.n_trees) if limit > 0 else e.t1) - t0
    var d = e.d
    var k = e.k
    var rule = e.rule
    var split = rule == SHAP_IMP_RULE_CB_SPLIT
    var pairs = split and inter  # lane w1060: a chunk's class matrix (rows x sd x sd x k), spread to the columns
    var sd = e.sd
    var xd = e.xd
    var sl = max(slots, 1)
    # under SHAP_IMP_RULE_CB_SPLIT the projection uploads the rows itself (no second copy of X)
    var dx = ctx.enqueue_create_buffer[DType.float32](1 if split else n * d)
    if not split:
        fold_x_fill(ctx, dx, x, n * d)  # host rows, or a hand-off slot (lane w833)
    var batch = Optional[CatBoostProjectedBatch]()
    var walk = F32P(unsafe_from_address=Int(dx.unsafe_ptr()))
    if split:
        ref cb = fo.catboost.value()
        batch = cb.features.project(ctx, x, n, d, keys_addr, info_addr, keyed)
        walk = F32P(unsafe_from_address=Int(batch.value().x.unsafe_ptr()))
        if batch.value().hashes:
            # A batch that HASHES categories: the projection has enqueued the hash stage and the small status copy;
            # one synchronize, read the status; invalid raises with dst untouched and nothing else enqueued.
            # Old cost (lane cxd, a stream event: no create_event in Mojo's DeviceContext, stream() raises on Metal,
            # gbdt/gpu_lib/gpu_base.mojo:134): one event wait + one copy + one synchronize; new cost: two
            # synchronizes + one copy. Every other batch and rule: one copy and one synchronize, unchanged.
            ctx.synchronize()
            batch.value().check_categories(fo.catboost.value().features.categories, n)
    if missing_set and not split:
        ctx.enqueue_function[imp_missing_kernel](
            Int64(n * d), missing, dx.unsafe_ptr(), grid_dim=_grid(n * d), block_dim=TPB)
    var sfeat = I32P(unsafe_from_address=Int(fo.shap_feat.unsafe_ptr() if split else fo.feat.unsafe_ptr()))
    var dphic = ctx.enqueue_create_buffer[DType.float32](max(n * sd * k, 1) if split else 1)
    var nanflag = List[DeviceBuffer[DType.int32]]()
    var nanhost = List[HostBuffer[DType.int32]]()
    if e.nref > 0:
        # lane shap-gbdt-1: the rows' NaN check, read after `_check_meta`'s synchronize (no extra one)
        _nan_enqueue(ctx, e, walk, n, nanflag, nanhost)
    # cells of width 1 (one value per leaf); the bounds of xtrees/shap_device.mojo
    var rows = max(1, min(n, BUF_BYTES // (nt * sl * ((1 + sl) if inter else 1) * 4)))
    rows = max(1, min(rows, UNITS_MAX // nt))
    if inter:
        rows = max(1, min(rows, INTER_FOLD_UNITS_MAX // max(d * d * k, 1)))
    if pairs:
        rows = max(1, min(rows, INTER_FOLD_UNITS_MAX // max(sd * sd * k, 1)))
    var dpsi = ctx.enqueue_create_buffer[DType.float32](max(rows * sd * sd * k, 1) if pairs else 1)
    var vbuf = ctx.enqueue_create_buffer[DType.float32](rows * nt * sl)
    var ibuf = ctx.enqueue_create_buffer[DType.float32](rows * nt * sl * sl if inter else 1)
    var dphi = ctx.enqueue_create_buffer[DType.float32](n * d * k if (inter or not own) else 1)
    var own_cells = n * k * (d + 1) * ((d + 1) if inter else 1)
    var dout = ctx.enqueue_create_buffer[DType.float32](own_cells if own else (n * d * d * k if inter else 1))
    # the tables a tree indexes start at tree t0 (the first tree but for a prediction's own range)
    var off = fo.off.unsafe_ptr().unsafe_offset(t0)
    var tgroup = fo.tgroup.unsafe_ptr().unsafe_offset(t0)
    var slot = e.slot.unsafe_ptr().unsafe_offset(t0 * sd)
    var tscale = e.tscale.unsafe_ptr().unsafe_offset(t0)
    var means = ctx.enqueue_create_buffer[DType.float32](max(e.n_nodes, 1) if approx else 1)
    if approx:
        _enqueue_means(ctx, fo, e, means)
        if inter:
            enqueue_fill(ctx, ibuf, Float32(0.0))  # this approximation has no pairs
    var r0 = 0
    while r0 < n:  # driver-loop: over row chunks (buffer-bounded launches; no drain or read-back per chunk)
        var rc = min(rows, n - r0)
        var tu = nt * rc
        if approx:
            comptime for CB in range(3):
                if rule == CB:
                    ctx.enqueue_function[imp_saabas_kernel[CB]](
                        Int32(tu), Int32(rc), Int32(sd), Int32(xd), Int32(sl), off, fo.feat.unsafe_ptr(), sfeat,
                        fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(), fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(),
                        fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(), tscale, slot, walk,
                        Int32(r0), means.unsafe_ptr(), vbuf.unsafe_ptr(), e.meta.unsafe_ptr(), grid_dim=_grid(tu),
                        block_dim=TPB)
        comptime for wi in range(SHAP_PATH_WIDTHS):
            comptime W = 8 << wi
            if width == W and not approx:
                if inter:
                    comptime for CB in range(3):
                        if rule == CB:
                            ctx.enqueue_function[imp_inter_tree_kernel[W, CB]](
                                Int32(tu), Int32(rc), Int32(sd), Int32(xd), Int32(sl), off, fo.feat.unsafe_ptr(),
                                sfeat, fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(), fo.right.unsafe_ptr(),
                                fo.flags.unsafe_ptr(), fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(),
                                fo.cats.unsafe_ptr(), fo.value.unsafe_ptr(), e.parent.unsafe_ptr(),
                                e.cover.unsafe_ptr(), tscale, slot, walk, Int32(r0),
                                vbuf.unsafe_ptr(), ibuf.unsafe_ptr(), e.meta.unsafe_ptr(), grid_dim=_grid(tu),
                                block_dim=TPB)
                else:
                    # sd and xd are d except under SHAP_IMP_RULE_CB_SPLIT (the class slots, the prepared width)
                    comptime for CB in range(3):
                        if rule == CB:
                            ctx.enqueue_function[imp_tree_kernel[W, CB]](
                                Int32(tu), Int32(rc), Int32(sd), Int32(xd), Int32(sl), off,
                                fo.feat.unsafe_ptr(), sfeat, fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(),
                                fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(), fo.cat_off.unsafe_ptr(),
                                fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(), fo.value.unsafe_ptr(),
                                e.parent.unsafe_ptr(), e.cover.unsafe_ptr(), tscale,
                                slot, walk, Int32(r0), vbuf.unsafe_ptr(), e.meta.unsafe_ptr(),
                                grid_dim=_grid(tu), block_dim=TPB)
        var fu = d * k * rc
        if split:
            # the class values of this chunk into dphic (the group fold over the class slots, width sd)
            var su = sd * k * rc
            if su > 0:  # no class (every tree a single leaf): phic stays empty
                ctx.enqueue_function[imp_group_fold_kernel](
                    Int32(su), Int32(r0), Int32(rc), Int32(nt), Int32(sd), Int32(k), Int32(sl), slot,
                    tgroup, vbuf.unsafe_ptr(), dphic.unsafe_ptr(), grid_dim=_grid(su), block_dim=TPB)
        elif own and not inter:
            ctx.enqueue_function[imp_contrib_fold_kernel](
                Int32(fu), Int32(r0), Int32(rc), Int32(nt), Int32(d), Int32(k), Int32(sl), slot,
                tgroup, vbuf.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(fu), block_dim=TPB)
        else:
            ctx.enqueue_function[imp_group_fold_kernel](
                Int32(fu), Int32(r0), Int32(rc), Int32(nt), Int32(d), Int32(k), Int32(sl), slot,
                tgroup, vbuf.unsafe_ptr(), dphi.unsafe_ptr(), grid_dim=_grid(fu), block_dim=TPB)
        if pairs:
            # the class matrix of this chunk with its diagonal, then its pairs shared among the input columns
            var qu = sd * sd * k * rc
            var gu = sd * k * rc
            if qu > 0:
                ctx.enqueue_function[inter_fold_kernel](
                    Int32(qu), Int32(0), Int32(rc), Int32(nt), Int32(sd), Int32(k), Int32(sl), slot,
                    Int32(1), tgroup, ibuf.unsafe_ptr(), dpsi.unsafe_ptr(), grid_dim=_grid(qu), block_dim=TPB)
                ctx.enqueue_function[inter_diag_kernel](
                    Int32(gu), Int32(sd), Int32(k), dphic.unsafe_ptr().unsafe_offset(r0 * sd * k), dpsi.unsafe_ptr(),
                    grid_dim=_grid(gu), block_dim=TPB)
            var bu = rc * d * d * k
            ctx.enqueue_function[imp_pair_spread_kernel](
                Int32(bu), Int32(r0), Int32(d), Int32(k), Int32(sd), Int32(1) if own else Int32(0),
                fo.shap_feat_off.unsafe_ptr(), fo.shap_feat_cls.unsafe_ptr(), fo.shap_cls_off.unsafe_ptr(),
                dpsi.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(bu), block_dim=TPB)
        elif inter and own:
            var cu = d * d * k * rc
            ctx.enqueue_function[imp_inter_contrib_fold_kernel](
                Int32(cu), Int32(r0), Int32(rc), Int32(nt), Int32(d), Int32(k), Int32(sl), slot,
                tgroup, ibuf.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(cu), block_dim=TPB)
        elif inter:
            var iu = d * d * k * rc
            ctx.enqueue_function[inter_fold_kernel](
                Int32(iu), Int32(r0), Int32(rc), Int32(nt), Int32(d), Int32(k), Int32(sl), slot,
                Int32(1), tgroup, ibuf.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(iu),
                block_dim=TPB)
        r0 += rc
    if split:
        # the classes to the input columns (CatBoost's equal split), in the requested layout; the interaction values'
        # columns' own values into `dphi`, which the diagonal below reads
        var pu = n * d * k
        var plain = own and not inter
        var spread_dst = dout.unsafe_ptr() if plain else dphi.unsafe_ptr()
        ctx.enqueue_function[imp_class_spread_kernel](
            Int32(pu), Int32(d), Int32(k), Int32(sd), Int32(1) if plain else Int32(0), fo.shap_feat_off.unsafe_ptr(),
            fo.shap_feat_cls.unsafe_ptr(), fo.shap_cls_off.unsafe_ptr(), dphic.unsafe_ptr(), spread_dst,
            grid_dim=_grid(pu), block_dim=TPB)
    var dres = _launch_tail(ctx, e, dphi, dout, n, d, k, inter, own)
    if dst < 0:
        # a hand-off slot (lane w1041; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT): left there on the device
        if dres:
            fold_x_store_into(ctx, dst, dout, len(dout))
        else:
            fold_x_store_into(ctx, dst, dphi, len(dphi))
    elif dres:
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=dst), src_buf=dout)
    else:
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=dst), src_buf=dphi)
    _check_meta(ctx, e.meta, 0)
    if e.nref > 0:
        shap_imp_nan_refusal(Int(nanhost[0].unsafe_ptr()[unsafe_offset=0]))
    _ = nanflag^
    _ = nanhost^
    _ = vbuf^
    _ = ibuf^
    _ = dphi^
    _ = dphic^
    _ = dpsi^
    _ = dout^
    _ = dx^
    _ = batch^  # the prepared matrix the walks read
    _ = means^


def _enqueue_means(ctx: DeviceContext, mut fo: _DeviceForest, mut e: _ImpShapDevice,
                   mut means: DeviceBuffer[DType.float32]) raises:
    """Every node's mean under the explainer's covers (xtrees/shap_imported.mojo `shap_imp_mean_unit`): one launch for
    the nodes' depths, then one a depth, deepest first. Enqueued only."""
    var nn = e.n_nodes
    var level = ctx.enqueue_create_buffer[DType.int32](max(nn, 1))
    ctx.enqueue_function[imp_level_kernel](
        Int32(nn), fo.off.unsafe_ptr(), Int32(e.n_trees), e.parent.unsafe_ptr(), level.unsafe_ptr(),
        grid_dim=_grid(nn), block_dim=TPB)
    for back in range(e.depth + 1):  # driver-loop: over the forest's depths, deepest first
        ctx.enqueue_function[imp_mean_kernel](
            Int32(nn), Int32(e.depth - back), fo.off.unsafe_ptr(), Int32(e.n_trees), fo.feat.unsafe_ptr(),
            fo.left.unsafe_ptr(), fo.right.unsafe_ptr(), fo.value.unsafe_ptr(), e.cover.unsafe_ptr(),
            level.unsafe_ptr(), means.unsafe_ptr(), grid_dim=_grid(nn), block_dim=TPB)
    ctx.synchronize()  # the queued launches read `level`: it lives until they end
    _ = level^


def _launch_tail(ctx: DeviceContext, mut e: _ImpShapDevice, mut dphi: DeviceBuffer[DType.float32],
                 mut dout: DeviceBuffer[DType.float32], n: Int, d: Int, k: Int, inter: Bool, own: Bool) raises -> Bool:
    """The layout's last launches (diagonal, bias cells); True when the result is in dout, False in dphi."""
    if own:
        if inter:
            var cdu = n * d * k
            ctx.enqueue_function[imp_inter_contrib_diag_kernel](
                Int32(cdu), Int32(d), Int32(k), dphi.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(cdu),
                block_dim=TPB)
        var bu = n * k
        ctx.enqueue_function[imp_contrib_bias_kernel](
            Int32(bu), Int32(d), Int32(k), Int32(1) if inter else Int32(0), e.ev.unsafe_ptr(), dout.unsafe_ptr(),
            grid_dim=_grid(bu), block_dim=TPB)
        return True
    if inter:
        var du = n * d * k
        ctx.enqueue_function[inter_diag_kernel](
            Int32(du), Int32(d), Int32(k), dphi.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(du), block_dim=TPB)
        return True
    return False


def _run(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int, inter: Bool, own: Bool = False,
         keys_addr: Int = 0, info_addr: Int = 0, keyed: Int = 0, approx: Bool = False, missing_set: Bool = False,
         missing: Float32 = 0.0, limit: Int = 0) raises:
    var lease = _shap_lease(handle)
    var model_lease = import_device_lease(lease[].model)
    if n == 0:
        return
    _run_on(_ctx(), model_lease[], lease[], x, dst, n, slots, width, inter, own, keys_addr, info_addr, keyed,
            approx, missing_set, missing, limit)
    _ = model_lease^  # the buffers live through the launches and the result's copy
    _ = lease^


def import_shap_contribs(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int, inter: Bool,
                         keys_addr: Int = 0, info_addr: Int = 0, keyed: Int = 0, approx: Bool = False,
                         missing_set: Bool = False, missing: Float32 = 0.0) raises:
    """xtrees/tree_import_shap_host.mojo `import_shap_contribs` on the device (lane api-gaps-tab; the category keys:
    lane cxc-catboost)."""
    _run(handle, x, dst, n, slots, width, inter, True, keys_addr, info_addr, keyed, approx, missing_set, missing)


def import_shap_values(handle: Int, x: Int, phi: Int, n: Int, slots: Int, width: Int, approx: Bool = False,
                       limit: Int = 0) raises:
    _run(handle, x, phi, n, slots, width, False, approx=approx, limit=limit)


def import_shap_interactions(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int, limit: Int = 0) raises:
    _run(handle, x, dst, n, slots, width, True, limit=limit)


# ------------------------------------------- the interventional values (lane w1060; xtrees/shap_imported.mojo)


def imp_margin_kernel[CB: Int](units: Int64, k: Int32, xd: Int32, n_trees: Int32, off: I32P, tgroup: I32P, feat: I32P,
                               thr: F32P, left: I32P, right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P,
                               cats: U32P, value: F32P, tscale: F32P, base: F32P, avg: Float32, x: F32P, margin: F32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_margin_unit[CB](u, Int(k), Int(xd), Int(n_trees), off, tgroup, feat, thr, left, right, flags, cat_off,
                                 cat_len, cats, value, tscale, base, avg, x, margin)


def imp_indep_kernel[W: Int, CB: Int](units: Int32, rows: Int32, bgs: Int32, d: Int32, xd: Int32, slots: Int32,
                                      off: I32P, feat: I32P, sfeat: I32P, thr: F32P, left: I32P, right: I32P,
                                      flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, value: F32P, tscale: F32P,
                                      slot: I32P, weights: F32P, x: F32P, r0: Int32, bg: F32P, b0: Int32, buf: F32P,
                                      meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_indep_unit[W, CB](u, Int(rows), Int(bgs), Int(d), Int(xd), Int(slots), off, feat, sfeat, thr, left,
                                   right, flags, cat_off, cat_len, cats, value, tscale, slot, weights,
                                   x.unsafe_offset(Int(r0) * Int(xd)), bg.unsafe_offset(Int(b0) * Int(xd)), buf, meta)


def imp_indep_factor_kernel[OUT: Int](units: Int64, r0: Int32, b0: Int32, bgs: Int32, k: Int32, scale: Float32,
                                      mx: F32P, mb: F32P, y: F32P, factor: F32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_indep_factor_unit[OUT](u, Int(r0), Int(b0), Int(bgs), Int(k), scale, mx, mb, y, factor)


def imp_indep_fold_kernel[SCALED: Bool](units: Int32, r0: Int32, rows: Int32, bgs: Int32, n_trees: Int32, d: Int32,
                                        k: Int32, slots: Int32, slot: I32P, tgroup: I32P, buf: F32P, factor: F32P,
                                        hi: F32P, lo: F32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_indep_fold_unit[SCALED](u, Int(r0), Int(rows), Int(bgs), Int(n_trees), Int(d), Int(k), Int(slots),
                                         slot, tgroup, buf, factor, hi, lo)


def imp_indep_mean_kernel(units: Int64, nb: Int32, hi: F32P, lo: F32P, dst: F32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_indep_mean_unit(u, Int(nb), hi, lo, dst)


def imp_out_mean_kernel[OUT: Int](units: Int32, nb: Int32, k: Int32, scale: Float32, mb: F32P, ev: F32P):
    var j = _uid()
    if j < Int(units):
        shap_imp_out_mean_unit[OUT](j, Int(nb), Int(k), scale, mb, ev)


def imp_two_classes_kernel(units: Int64, phi: F32P, dst: F32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_two_classes_unit(u, phi, dst)


def _enqueue_margins(ctx: DeviceContext, mut fo: _DeviceForest, mut e: _ImpShapDevice, nt: Int, x: F32P, n: Int,
                     mut margin: DeviceBuffer[DType.float32]) raises:
    """The n x k margins of the prepared rows at x (device) through the first nt trees, at most UNITS_MAX walks a launch.
    Enqueued only."""
    var avg = Float32(fo.n_trees // fo.per_iter) if fo.average else Float32(0.0)
    var rows = max(1, min(n, UNITS_MAX // nt))
    for r0 in range(0, n, rows):  # driver-loop: over chunks of rows (the walks of a launch)
        var units = min(rows, n - r0) * e.k
        comptime for CB in range(3):  # one instantiation per decision rule
            if e.rule == CB:
                ctx.enqueue_function[imp_margin_kernel[CB]](
                    Int64(units), Int32(e.k), Int32(e.xd), Int32(nt), fo.off.unsafe_ptr(), fo.tgroup.unsafe_ptr(),
                    fo.feat.unsafe_ptr(), fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(), fo.right.unsafe_ptr(),
                    fo.flags.unsafe_ptr(), fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(),
                    fo.value.unsafe_ptr(), e.tscale.unsafe_ptr(), fo.base.unsafe_ptr(), avg, x.unsafe_offset(r0 * e.xd),
                    margin.unsafe_ptr().unsafe_offset(r0 * e.k), grid_dim=_grid(units), block_dim=TPB)


def import_shap_background(handle: Int, bg: Int, nb: Int, out_code: Int, scale: Float32, ev_out: Int) raises:
    """xtrees/tree_import_shap_host.mojo `import_shap_background` on the device: the rows go up once, here, and stay
    with the explainer."""
    if nb < 1:
        raise Error("x_trees import shap: the interventional values need background rows")
    var lease = _shap_lease(handle)
    var model_lease = import_device_lease(lease[].model)
    var ctx = _ctx()
    ref e = lease[]
    ref fo = model_lease[]
    var kept = ctx.enqueue_create_buffer[DType.float32](nb * e.xd)
    if e.rule == SHAP_IMP_RULE_CB_SPLIT:
        var batch = fo.catboost.value().features.project(ctx, bg, nb, e.d, 0, 0, 0)
        ctx.enqueue_copy(dst_buf=kept, src_buf=batch.x)
        ctx.synchronize()
        if batch.hashes:
            batch.check_categories(fo.catboost.value().features.categories, nb)
        _ = batch^
    else:
        ctx.enqueue_copy(dst_buf=kept, src_ptr=F32P(unsafe_from_address=bg))
        ctx.synchronize()  # the copy reads the caller's rows
    if out_code == SHAP_OUT_LOGISTIC:
        var k = e.k
        var every = e.n_trees  # (a copy: the explainer is passed mutably beside it)
        var mb = ctx.enqueue_create_buffer[DType.float32](nb * k)
        var ev = ctx.enqueue_create_buffer[DType.float32](k)
        _enqueue_margins(ctx, fo, e, every, F32P(unsafe_from_address=Int(kept.unsafe_ptr())), nb, mb)
        ctx.enqueue_function[imp_out_mean_kernel[SHAP_OUT_LOGISTIC]](
            Int32(k), Int32(nb), Int32(k), scale * fo.scale, mb.unsafe_ptr(), ev.unsafe_ptr(), grid_dim=_grid(k), block_dim=TPB)
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=ev_out), src_buf=ev)
        ctx.synchronize()
        _ = mb^
        _ = ev^
    e.bg = List[DeviceBuffer[DType.float32]]()
    e.bg.append(kept^)
    e.nb = nb
    _ = model_lease^
    _ = lease^


def import_shap_interventional(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int, out_code: Int,
                               scale: Float32, y: Int, limit: Int, twice: Bool) raises:
    """xtrees/tree_import_shap_host.mojo `import_shap_interventional` on the device: x goes up once, then per chunk of
    rows and background rows one launch of the cells (tree x background row x row), one of the pairs' factors where the
    output is not the raw one, and one fold, then the mean, and the
    values come back once. No launch holds more than UNITS_MAX walks, and the chunks move no bit."""
    var lease = _shap_lease(handle)
    var model_lease = import_device_lease(lease[].model)
    if n == 0:
        return
    var ctx = _ctx()
    ref e = lease[]
    ref fo = model_lease[]
    var d = e.d
    var k = e.k
    var sd = e.sd
    var xd = e.xd
    var nb = e.nb
    var nt = min(limit, e.n_trees) if limit > 0 else e.n_trees
    var split = e.rule == SHAP_IMP_RULE_CB_SPLIT
    if nb < 1:
        raise Error("x_trees import shap: this explainer holds no background rows")
    var dx = ctx.enqueue_create_buffer[DType.float32](n * xd)
    if split:
        var batch = fo.catboost.value().features.project(ctx, x, n, d, 0, 0, 0)
        ctx.enqueue_copy(dst_buf=dx, src_buf=batch.x)
        ctx.synchronize()
        if batch.hashes:
            batch.check_categories(fo.catboost.value().features.categories, n)
        _ = batch^
    else:
        fold_x_fill(ctx, dx, x, n * d)  # host rows, or a hand-off slot
    var nanflag = List[DeviceBuffer[DType.int32]]()
    var nanhost = List[HostBuffer[DType.int32]]()
    var walk = F32P(unsafe_from_address=Int(dx.unsafe_ptr()))
    if e.nref > 0:
        _nan_enqueue(ctx, e, walk, n, nanflag, nanhost)
    var back = F32P(unsafe_from_address=Int(e.bg[0].unsafe_ptr()))
    var weights = shap_indep_weights(width)
    var dw = _up_f32(ctx, weights)
    var labels = out_code != SHAP_OUT_RAW and out_code != SHAP_OUT_LOGISTIC
    var dy = ctx.enqueue_create_buffer[DType.float32](n if labels else 1)
    if labels:
        ctx.enqueue_copy(dst_buf=dy, src_ptr=F32P(unsafe_from_address=y))
    var mx = ctx.enqueue_create_buffer[DType.float32](n * k if out_code != SHAP_OUT_RAW else 1)
    var mb = ctx.enqueue_create_buffer[DType.float32](nb * k if out_code != SHAP_OUT_RAW else 1)
    if out_code != SHAP_OUT_RAW:
        _enqueue_margins(ctx, fo, e, nt, walk, n, mx)
        _enqueue_margins(ctx, fo, e, nt, back, nb, mb)
    var sl = max(slots, 1)
    var walks = max(1, min(BUF_BYTES // (nt * sl * 4), UNITS_MAX // nt))  # (row, background row) pairs a launch
    var bgs = min(nb, walks)
    var rows = max(1, min(n, walks // bgs))
    var buf = ctx.enqueue_create_buffer[DType.float32](rows * bgs * nt * sl)
    var scaled = out_code != SHAP_OUT_RAW
    var factor = ctx.enqueue_create_buffer[DType.float32](rows * bgs * k if scaled else 1)
    var total = max(n * sd * k, 1)
    var hi = ctx.enqueue_create_buffer[DType.float32](total)
    var lo = ctx.enqueue_create_buffer[DType.float32](total)
    enqueue_fill(ctx, hi, Float32(0.0))
    enqueue_fill(ctx, lo, Float32(0.0))
    var sfeat = I32P(unsafe_from_address=Int(fo.shap_feat.unsafe_ptr() if split else fo.feat.unsafe_ptr()))
    var r0 = 0
    while r0 < n and sd > 0:  # driver-loop: over chunks of rows and background rows (buffer-bounded launches)
        var rc = min(rows, n - r0)
        var b0 = 0
        while b0 < nb:
            var bc = min(bgs, nb - b0)
            var units = nt * bc * rc
            comptime for wi in range(SHAP_PATH_WIDTHS):
                comptime W = 8 << wi
                if width == W:
                    comptime for CB in range(3):
                        if e.rule == CB:
                            ctx.enqueue_function[imp_indep_kernel[W, CB]](
                                Int32(units), Int32(rc), Int32(bc), Int32(sd), Int32(xd), Int32(sl),
                                fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(), sfeat, fo.thr.unsafe_ptr(),
                                fo.left.unsafe_ptr(), fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(),
                                fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(),
                                fo.value.unsafe_ptr(), e.tscale.unsafe_ptr(), e.slot.unsafe_ptr(), dw.unsafe_ptr(),
                                walk, Int32(r0), back, Int32(b0), buf.unsafe_ptr(), e.meta.unsafe_ptr(),
                                grid_dim=_grid(units), block_dim=TPB)
            var fu = sd * k * rc
            comptime for OUT in range(SHAP_OUT_RAW + 1, 4):  # an output that is not the raw one: its factors first
                if out_code == OUT:
                    var qu = rc * bc * k
                    ctx.enqueue_function[imp_indep_factor_kernel[OUT]](
                        Int64(qu), Int32(r0), Int32(b0), Int32(bc), Int32(k), scale * fo.scale, mx.unsafe_ptr(),
                        mb.unsafe_ptr(), dy.unsafe_ptr(), factor.unsafe_ptr(), grid_dim=_grid(qu), block_dim=TPB)
            if scaled:
                ctx.enqueue_function[imp_indep_fold_kernel[True]](
                    Int32(fu), Int32(r0), Int32(rc), Int32(bc), Int32(nt), Int32(sd), Int32(k), Int32(sl),
                    e.slot.unsafe_ptr(), fo.tgroup.unsafe_ptr(), buf.unsafe_ptr(), factor.unsafe_ptr(),
                    hi.unsafe_ptr(), lo.unsafe_ptr(), grid_dim=_grid(fu), block_dim=TPB)
            else:
                ctx.enqueue_function[imp_indep_fold_kernel[False]](
                    Int32(fu), Int32(r0), Int32(rc), Int32(bc), Int32(nt), Int32(sd), Int32(k), Int32(sl),
                    e.slot.unsafe_ptr(), fo.tgroup.unsafe_ptr(), buf.unsafe_ptr(), factor.unsafe_ptr(),
                    hi.unsafe_ptr(), lo.unsafe_ptr(), grid_dim=_grid(fu), block_dim=TPB)
            b0 += bc
        r0 += rc
    var phi = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.enqueue_function[imp_indep_mean_kernel](
        Int64(total), Int32(nb), hi.unsafe_ptr(), lo.unsafe_ptr(), phi.unsafe_ptr(), grid_dim=_grid(total),
        block_dim=TPB)
    var cells = n * d * k
    var spread = ctx.enqueue_create_buffer[DType.float32](cells if split else 1)
    if split:
        ctx.enqueue_function[imp_class_spread_kernel](
            Int32(cells), Int32(d), Int32(k), Int32(sd), Int32(0), fo.shap_feat_off.unsafe_ptr(),
            fo.shap_feat_cls.unsafe_ptr(), fo.shap_cls_off.unsafe_ptr(), phi.unsafe_ptr(), spread.unsafe_ptr(),
            grid_dim=_grid(cells), block_dim=TPB)
    var both = ctx.enqueue_create_buffer[DType.float32](2 * cells if twice else 1)
    if twice:
        var one = F32P(unsafe_from_address=Int(spread.unsafe_ptr() if split else phi.unsafe_ptr()))
        ctx.enqueue_function[imp_two_classes_kernel](
            Int64(cells), one, both.unsafe_ptr(), grid_dim=_grid(cells), block_dim=TPB)
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=dst), src_buf=both)
    elif split:
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=dst), src_buf=spread)
    else:
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=dst), src_buf=phi)
    _check_meta(ctx, e.meta, 0)
    if e.nref > 0:
        shap_imp_nan_refusal(Int(nanhost[0].unsafe_ptr()[unsafe_offset=0]))
    _ = nanflag^
    _ = nanhost^
    _ = both^
    _ = spread^
    _ = phi^
    _ = hi^
    _ = lo^
    _ = buf^
    _ = factor^
    _ = mx^
    _ = mb^
    _ = dy^
    _ = dw^
    _ = len(weights)
    _ = dx^
    _ = model_lease^
    _ = lease^


def import_shap_release(handle: Int) raises:
    var released = _shap_pop(handle)
    _ctx().synchronize()
    _ = released^


def import_shap_release_model(handle: Int) raises:
    """`import_shap_release`, then the release of the explainer's model in
    this image's import registry (lane shap-gbdt-1: TreeExplainer over a
    GradientBoosting model loads the model's converted forest itself and
    owns it, so one release frees both)."""
    var released = _shap_pop(handle)
    _ctx().synchronize()
    var model = released[].model
    _ = released^
    import_release(model)
