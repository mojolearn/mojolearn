# SPDX-License-Identifier: Apache-2.0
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
from core.shared_slot import SharedSlot
from core.registry_lock import RegistryLock, RegistryHold
from std.memory import ArcPointer
from xtrees.tree_import_device import import_device_lease, _DeviceForest, _ctx
from xtrees.tree_import_units import U32P
from xtrees.shap import (
    F32P, I32P, SHAP_META_BAD, SHAP_META_WORDS, shap_group_fold_unit,
)
from xtrees.shap_device import depth_kernel, slot_kernel, inter_fold_kernel, inter_diag_kernel, BUF_BYTES, UNITS_MAX
from xtrees.shap_device import INTER_FOLD_UNITS_MAX
from xtrees.shap_imported import (
    shap_imp_parent_unit, shap_imp_cover_unit, shap_imp_cover_f32_unit, shap_imp_scale_unit, shap_imp_ev_part_unit,
    shap_imp_ev_fold_unit, shap_imp_tree_unit, shap_imp_inter_tree_unit, shap_imp_contrib_fold_unit,
    shap_imp_inter_contrib_fold_unit, shap_imp_inter_contrib_diag_unit, shap_imp_contrib_bias_unit,
)
# lane shap-gbdt-1: the NaN refusal of a GradientBoosting forest, and the release of a forest the explainer loaded
from xtrees.shap_imported import SHAP_IMP_NAN_NONE, shap_imp_nan_unit, shap_imp_nan_refusal
from xtrees.tree_import_device import _up_i32, import_release
from xtrees.tree_import import IMP_CATBOOST_CATEGORICAL_SHAP

comptime TPB = 128


@always_inline
def _uid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _grid(units: Int) -> Int:
    return (units + TPB - 1) // TPB


def imp_parent_kernel(units: Int32, off: I32P, n_trees: Int32, feat: I32P, left: I32P, right: I32P, d: Int32,
                      parent: I32P, mark: I32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_parent_unit(u, off, Int(n_trees), feat, left, right, Int(d), parent, mark, meta)


def imp_cover_kernel(units: Int32, nb: Int32, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P,
                     flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, bg: F32P, d: Int32, count: I32P,
                     meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_cover_unit(u, Int(nb), off, feat, thr, left, right, flags, cat_off, cat_len, cats, bg, Int(d),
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


def imp_tree_kernel[W: Int](units: Int32, rows: Int32, d: Int32, slots: Int32, off: I32P, feat: I32P, thr: F32P,
                            left: I32P, right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P,
                            value: F32P, parent: I32P, cover: F32P, tscale: F32P, slot: I32P, x: F32P, r0: Int32,
                            buf: F32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_tree_unit[W](u, Int(rows), Int(d), Int(slots), off, feat, thr, left, right, flags, cat_off,
                              cat_len, cats, value, parent, cover, tscale, slot, x.unsafe_offset(Int(r0) * Int(d)),
                              buf, meta)


def imp_inter_tree_kernel[W: Int](units: Int32, rows: Int32, d: Int32, slots: Int32, off: I32P, feat: I32P,
                                  thr: F32P, left: I32P, right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P,
                                  cats: U32P, value: F32P, parent: I32P, cover: F32P, tscale: F32P, slot: I32P,
                                  x: F32P, r0: Int32, vbuf: F32P, ibuf: F32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_imp_inter_tree_unit[W](u, Int(rows), Int(d), Int(slots), off, feat, thr, left, right, flags, cat_off,
                                    cat_len, cats, value, parent, cover, tscale, slot,
                                    x.unsafe_offset(Int(r0) * Int(d)), vbuf, ibuf, meta)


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

    def __init__(out self, ctx: DeviceContext, model: Int, d: Int, k: Int, n_trees: Int, n_nodes: Int) raises:
        self.id = 0
        self.model = model
        self.d = d
        self.k = k
        self.n_trees = n_trees
        self.n_nodes = n_nodes
        self.parent = ctx.enqueue_create_buffer[DType.int32](n_nodes)
        self.slot = ctx.enqueue_create_buffer[DType.int32](n_trees * d)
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


# V2 (lane lock-device): the lock and the ArcPointer entries; name and version move together.
comptime _IMPORT_SHAP_DEVICE = SharedSlot[_ImpShapDeviceRegistry, "MojolearnTreesImportShapDeviceV2", 2]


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


def _nan_enqueue(ctx: DeviceContext, mut e: _ImpShapDevice, mut x: DeviceBuffer[DType.float32], n: Int,
                 mut flag: List[DeviceBuffer[DType.int32]], mut host: List[HostBuffer[DType.int32]]) raises:
    """Lane shap-gbdt-1: enqueue the NaN check of the n rows of x (a
    GradientBoosting forest, e.nref > 0) and the copy of its word into
    host[0]; the caller reads it after its own synchronize."""
    flag.append(ctx.enqueue_create_buffer[DType.int32](1))
    enqueue_fill(ctx, flag[0], Int32(SHAP_IMP_NAN_NONE))
    ctx.enqueue_function[imp_nan_kernel](
        Int32(n), Int32(e.d), x.unsafe_ptr(), e.refuse[0].unsafe_ptr(), Int32(e.nref), flag[0].unsafe_ptr(),
        grid_dim=_grid(n), block_dim=TPB)
    host.append(ctx.enqueue_create_host_buffer[DType.int32](1))
    ctx.enqueue_copy(dst_ptr=host[0].unsafe_ptr(), src_buf=flag[0])


def import_shap_prepare(model: Int, bg: Int, nb: Int, d: Int, ev_out: Int, meta_out: Int) raises -> Int:
    """xtrees/tree_import_shap_host.mojo `import_shap_prepare` on the device."""
    var model_lease = import_device_lease(model)
    var ctx = _ctx()
    var e = _prepare_nodes(ctx, model_lease[], model, bg, nb, d, ev_out, meta_out)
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
                   meta_out: Int) raises -> _ImpShapDevice:
    if d != fo.n_features:
        raise Error("ValueError: TreeExplainer: the data has " + String(d) + " features; the model reads "
                    + String(fo.n_features))
    if fo.catboost and fo.catboost.value().width != fo.n_features:
        # lane cxb-catboost: xtrees/tree_import_shap_host.mojo `_prepare_on`, the same test and words: a model with
        # only numerical splits is explained (scale and biases as float32 tree weights and bases, uploaded with the
        # forest); one-hot and CTR splits read projected columns the explainer entries cannot build.
        raise Error(IMP_CATBOOST_CATEGORICAL_SHAP)
    if fo.linear:
        # lane gbdt-gaps-1: a linear leaf is a function of the row, not one value: TreeSHAP does not apply
        raise Error("NotImplementedError: TreeExplainer: a LightGBM model with linear trees (linear_tree=True) is"
                    " not a sum of leaf values; tree SHAP values do not apply to it")
    var nt = fo.n_trees
    var nn = fo.n_nodes
    var k = fo.n_groups
    var e = _ImpShapDevice(ctx, model, d, k, nt, nn)
    if len(fo.nan_refuse) > 0:
        # lane shap-gbdt-1: a GradientBoosting forest's refused features, uploaded once per explainer
        e.nref = len(fo.nan_refuse)
        e.refuse.append(_up_i32(ctx, fo.nan_refuse))
    ctx.enqueue_function[imp_parent_kernel](
        Int32(nn), fo.off.unsafe_ptr(), Int32(nt), fo.feat.unsafe_ptr(), fo.left.unsafe_ptr(), fo.right.unsafe_ptr(),
        Int32(d), e.parent.unsafe_ptr(), e.slot.unsafe_ptr(), e.meta.unsafe_ptr(), grid_dim=_grid(nn), block_dim=TPB)
    ctx.enqueue_function[slot_kernel](
        Int32(nt), Int32(d), e.slot.unsafe_ptr(), e.meta.unsafe_ptr(), grid_dim=_grid(nt), block_dim=TPB)
    ctx.enqueue_function[depth_kernel](
        Int32(nn), fo.off.unsafe_ptr(), Int32(nt), e.parent.unsafe_ptr(), e.meta.unsafe_ptr(), grid_dim=_grid(nn),
        block_dim=TPB)
    if nb > 0:
        var dbg = ctx.enqueue_create_buffer[DType.float32](nb * d)
        ctx.enqueue_copy(dst_buf=dbg, src_ptr=F32P(unsafe_from_address=bg))
        var nanflag = List[DeviceBuffer[DType.int32]]()
        var nanhost = List[HostBuffer[DType.int32]]()
        if e.nref > 0:
            # lane shap-gbdt-1: the background rows' NaN check, read after the synchronize below
            _nan_enqueue(ctx, e, dbg, nb, nanflag, nanhost)
        var counts = ctx.enqueue_create_buffer[DType.int32](nn)
        enqueue_fill(ctx, counts, Int32(0))
        var cu = nt * nb
        ctx.enqueue_function[imp_cover_kernel](
            Int32(cu), Int32(nb), fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(), fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(),
            fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(), fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(),
            fo.cats.unsafe_ptr(), dbg.unsafe_ptr(), Int32(d), counts.unsafe_ptr(), e.meta.unsafe_ptr(),
            grid_dim=_grid(cu), block_dim=TPB)
        ctx.enqueue_function[imp_cover_f32_kernel](
            Int32(nn), counts.unsafe_ptr(), e.cover.unsafe_ptr(), grid_dim=_grid(nn), block_dim=TPB)
        # the copy and the kernels read dbg and counts: finish before they are freed
        ctx.synchronize()
        if e.nref > 0:
            shap_imp_nan_refusal(Int(nanhost[0].unsafe_ptr()[0]))
        _ = nanflag^
        _ = nanhost^
        _ = dbg^
        _ = counts^
    else:
        if len(fo.cover) != nn:
            raise Error("NotImplementedError: TreeExplainer: this model's file stores no node covers (XGBoost"
                        " sum_hessian, LightGBM internal_count and leaf_count, CatBoost leaf_weights); pass background data")
        ctx.enqueue_copy(dst_buf=e.cover, src_ptr=F32P(unsafe_from_address=Int(fo.cover.unsafe_ptr())))
    var avg = Float32(nt // fo.per_iter) if fo.average else Float32(0.0)
    ctx.enqueue_function[imp_scale_kernel](
        Int32(nt), fo.tweight.unsafe_ptr(), avg, e.tscale.unsafe_ptr(), grid_dim=_grid(nt), block_dim=TPB)
    var part = ctx.enqueue_create_buffer[DType.float32](nt)
    ctx.enqueue_function[imp_ev_part_kernel](
        Int32(nt), fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(), fo.value.unsafe_ptr(), e.cover.unsafe_ptr(),
        e.tscale.unsafe_ptr(), part.unsafe_ptr(), grid_dim=_grid(nt), block_dim=TPB)
    # the expected value lands in the explainer's own buffer (kept for the bias cells; lane api-gaps-tab: it was a
    # temporary of the same size)
    ctx.enqueue_function[imp_ev_fold_kernel](
        Int32(k), Int32(nt), fo.tgroup.unsafe_ptr(), fo.base.unsafe_ptr(), avg, part.unsafe_ptr(), e.ev.unsafe_ptr(),
        grid_dim=_grid(k), block_dim=TPB)
    ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=ev_out), src_buf=e.ev)
    _check_meta(ctx, e.meta, meta_out)
    _ = part^
    return e^


def _run_on(ctx: DeviceContext, mut fo: _DeviceForest, mut e: _ImpShapDevice, x: Int, dst: Int, n: Int,
            slots: Int, width: Int, inter: Bool, own: Bool = False) raises:
    """`own` (lane api-gaps-tab): the result in the model's own layout (xtrees/tree_import_shap_host.mojo
    `_run_on`), written by the layout's fold kernels on the device and downloaded once; chosen once per call."""
    var nt = e.n_trees
    var d = e.d
    var k = e.k
    var sl = max(slots, 1)
    var dx = ctx.enqueue_create_buffer[DType.float32](n * d)
    ctx.enqueue_copy(dst_buf=dx, src_ptr=F32P(unsafe_from_address=x))
    var nanflag = List[DeviceBuffer[DType.int32]]()
    var nanhost = List[HostBuffer[DType.int32]]()
    if e.nref > 0:
        # lane shap-gbdt-1: the rows' NaN check, read after `_check_meta`'s synchronize (no extra one)
        _nan_enqueue(ctx, e, dx, n, nanflag, nanhost)
    # cells of width 1 (one value per leaf); the bounds of xtrees/shap_device.mojo
    var rows = max(1, min(n, BUF_BYTES // (nt * sl * ((1 + sl) if inter else 1) * 4)))
    rows = max(1, min(rows, UNITS_MAX // nt))
    if inter:
        rows = max(1, min(rows, INTER_FOLD_UNITS_MAX // max(d * d * k, 1)))
    var vbuf = ctx.enqueue_create_buffer[DType.float32](rows * nt * sl)
    var ibuf = ctx.enqueue_create_buffer[DType.float32](rows * nt * sl * sl if inter else 1)
    var dphi = ctx.enqueue_create_buffer[DType.float32](n * d * k if (inter or not own) else 1)
    var own_cells = n * k * (d + 1) * ((d + 1) if inter else 1)
    var dout = ctx.enqueue_create_buffer[DType.float32](own_cells if own else (n * d * d * k if inter else 1))
    var r0 = 0
    while r0 < n:  # driver-loop: over row chunks (buffer-bounded launches; no drain or read-back per chunk)
        var rc = min(rows, n - r0)
        var tu = nt * rc
        comptime for wi in range(6):
            comptime W = 8 << wi
            if width == W:
                if inter:
                    ctx.enqueue_function[imp_inter_tree_kernel[W]](
                        Int32(tu), Int32(rc), Int32(d), Int32(sl), fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(),
                        fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(), fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(),
                        fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(), fo.value.unsafe_ptr(),
                        e.parent.unsafe_ptr(), e.cover.unsafe_ptr(), e.tscale.unsafe_ptr(), e.slot.unsafe_ptr(),
                        dx.unsafe_ptr(), Int32(r0), vbuf.unsafe_ptr(), ibuf.unsafe_ptr(), e.meta.unsafe_ptr(),
                        grid_dim=_grid(tu), block_dim=TPB)
                else:
                    ctx.enqueue_function[imp_tree_kernel[W]](
                        Int32(tu), Int32(rc), Int32(d), Int32(sl), fo.off.unsafe_ptr(), fo.feat.unsafe_ptr(),
                        fo.thr.unsafe_ptr(), fo.left.unsafe_ptr(), fo.right.unsafe_ptr(), fo.flags.unsafe_ptr(),
                        fo.cat_off.unsafe_ptr(), fo.cat_len.unsafe_ptr(), fo.cats.unsafe_ptr(), fo.value.unsafe_ptr(),
                        e.parent.unsafe_ptr(), e.cover.unsafe_ptr(), e.tscale.unsafe_ptr(), e.slot.unsafe_ptr(),
                        dx.unsafe_ptr(), Int32(r0), vbuf.unsafe_ptr(), e.meta.unsafe_ptr(), grid_dim=_grid(tu),
                        block_dim=TPB)
        var fu = d * k * rc
        if own and not inter:
            ctx.enqueue_function[imp_contrib_fold_kernel](
                Int32(fu), Int32(r0), Int32(rc), Int32(nt), Int32(d), Int32(k), Int32(sl), e.slot.unsafe_ptr(),
                fo.tgroup.unsafe_ptr(), vbuf.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(fu), block_dim=TPB)
        else:
            ctx.enqueue_function[imp_group_fold_kernel](
                Int32(fu), Int32(r0), Int32(rc), Int32(nt), Int32(d), Int32(k), Int32(sl), e.slot.unsafe_ptr(),
                fo.tgroup.unsafe_ptr(), vbuf.unsafe_ptr(), dphi.unsafe_ptr(), grid_dim=_grid(fu), block_dim=TPB)
        if inter and own:
            var cu = d * d * k * rc
            ctx.enqueue_function[imp_inter_contrib_fold_kernel](
                Int32(cu), Int32(r0), Int32(rc), Int32(nt), Int32(d), Int32(k), Int32(sl), e.slot.unsafe_ptr(),
                fo.tgroup.unsafe_ptr(), ibuf.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(cu), block_dim=TPB)
        elif inter:
            var iu = d * d * k * rc
            ctx.enqueue_function[inter_fold_kernel](
                Int32(iu), Int32(r0), Int32(rc), Int32(nt), Int32(d), Int32(k), Int32(sl), e.slot.unsafe_ptr(),
                Int32(1), fo.tgroup.unsafe_ptr(), ibuf.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(iu),
                block_dim=TPB)
        r0 += rc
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
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=dst), src_buf=dout)
    elif inter:
        var du = n * d * k
        ctx.enqueue_function[inter_diag_kernel](
            Int32(du), Int32(d), Int32(k), dphi.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(du), block_dim=TPB)
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=dst), src_buf=dout)
    else:
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=dst), src_buf=dphi)
    _check_meta(ctx, e.meta, 0)
    if e.nref > 0:
        shap_imp_nan_refusal(Int(nanhost[0].unsafe_ptr()[0]))
    _ = nanflag^
    _ = nanhost^
    _ = vbuf^
    _ = ibuf^
    _ = dphi^
    _ = dout^
    _ = dx^


def _run(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int, inter: Bool, own: Bool = False) raises:
    var lease = _shap_lease(handle)
    var model_lease = import_device_lease(lease[].model)
    if n == 0:
        return
    _run_on(_ctx(), model_lease[], lease[], x, dst, n, slots, width, inter, own)
    _ = model_lease^  # the buffers live through the launches and the result's copy
    _ = lease^


def import_shap_contribs(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int, inter: Bool) raises:
    """xtrees/tree_import_shap_host.mojo `import_shap_contribs` on the device (lane api-gaps-tab)."""
    _run(handle, x, dst, n, slots, width, inter, True)


def import_shap_values(handle: Int, x: Int, phi: Int, n: Int, slots: Int, width: Int) raises:
    _run(handle, x, phi, n, slots, width, False)


def import_shap_interactions(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int) raises:
    _run(handle, x, dst, n, slots, width, True)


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
