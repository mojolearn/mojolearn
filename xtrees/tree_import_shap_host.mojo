# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TreeExplainer over an imported tree model on the host, for the CPU-only
binding (bindings/_mojolearn_x_trees_host.mojo) and the CPU verification
column (lane shap-interact-1, 2026-11-29): the units of
xtrees/shap_imported.mojo and the folds of xtrees/shap.mojo in the stage order
of xtrees/tree_import_shap_device.mojo, split over host tasks, so the bits are
the GPU columns' bits. GPU installs never import this file.

MODULE STATE: one registry (`_IMPORT_SHAP_HOST`, a SharedSlot) of prepared
explainers under monotonic handles, each holding the handle of its model in
xtrees/tree_import_host.mojo's registry (looked up at every call, so a closed
model is refused, never read). Only this image's entries write and read it;
the GPU image keeps its own under another slot name, and the door passes a
handle only to entries of the module that returned it (the model's own), so
the two copies never meet."""
from core.host_lanes import host_row_tasks
from core.host_parallel import host_parallelize
from core.shared_slot import SharedSlot
from xtrees.tree_import import ImportedForest
from xtrees.tree_import_host import _IMPORT_HOST
from xtrees.tree_import_units import U32P
from xtrees.shap import (
    F32P, I32P, SHAP_META_BAD, SHAP_META_DEPTH, SHAP_META_SLOTS, SHAP_META_WORDS, shap_depth_unit, shap_slot_unit,
    shap_group_fold_unit, shap_inter_fold_unit, shap_inter_diag_unit,
)
from xtrees.shap_imported import (
    shap_imp_parent_unit, shap_imp_cover_unit, shap_imp_cover_f32_unit, shap_imp_scale_unit, shap_imp_ev_part_unit,
    shap_imp_ev_fold_unit, shap_imp_tree_unit, shap_imp_inter_tree_unit, shap_imp_contrib_fold_unit,
    shap_imp_inter_contrib_fold_unit, shap_imp_inter_contrib_diag_unit, shap_imp_contrib_bias_unit,
)
# lane shap-gbdt-1: the NaN refusal of a GradientBoosting forest, and the release of a forest the explainer loaded
from xtrees.shap_imported import SHAP_IMP_NAN_NONE, shap_imp_nan_unit, shap_imp_nan_refusal
from xtrees.tree_import_host import import_release

comptime _BUF_FLOATS = 32 * 1024 * 1024


def _tasks_over[FuncType: def(Int) -> None](ref func: FuncType, units: Int, work: Int):
    """func(u) for u in [0, units), split over host tasks."""
    var tasks = host_row_tasks(units, work)
    var chunk = (units + tasks - 1) // max(tasks, 1)
    def _run(task: Int) {imm func, imm chunk, imm units}:
        for u in range(task * chunk, min(units, (task + 1) * chunk)):
            func(u)
    if tasks <= 1:
        _run(0)
    else:
        host_parallelize(_run, tasks)


struct _ImpShap(Movable):
    var id: Int
    var model: Int
    var d: Int
    var k: Int
    var n_trees: Int
    var n_nodes: Int
    var parent: List[Int32]
    var slot: List[Int32]
    var cover: List[Float32]
    var tscale: List[Float32]
    var meta: List[Int32]
    var ev: List[Float32]  # the expected value per output (the bias cells of the model's own layout)

    def __init__(out self, model: Int, d: Int, k: Int, n_trees: Int, n_nodes: Int):
        self.id = 0
        self.model = model
        self.d = d
        self.k = k
        self.n_trees = n_trees
        self.n_nodes = n_nodes
        self.parent = List[Int32](length=max(n_nodes, 1), fill=-1)
        self.slot = List[Int32](length=max(n_trees * d, 1), fill=0)
        self.cover = List[Float32](length=max(n_nodes, 1), fill=0.0)
        self.tscale = List[Float32](length=max(n_trees, 1), fill=0.0)
        self.meta = List[Int32](length=SHAP_META_WORDS, fill=0)
        self.ev = List[Float32](length=max(k, 1), fill=0.0)


struct _ImpShapRegistry(Defaultable, Movable):
    var entries: List[_ImpShap]
    var next_id: Int

    def __init__(out self):
        self.entries = List[_ImpShap]()
        self.next_id = 1

    def find(self, handle: Int) raises -> Int:
        for i in range(len(self.entries)):  # small-loop(entries: live explainers): registry lookup, not data
            if self.entries[i].id == handle:
                return i
        raise Error("unknown or released TreeExplainer handle of an imported model")


comptime _IMPORT_SHAP_HOST = SharedSlot[_ImpShapRegistry, "MojolearnTreesImportShapHostV1"]


def _nan_check(mut f: ImportedForest, x: Int, n: Int, d: Int) raises:
    """Lane shap-gbdt-1: refuse a NaN on a feature of `f.nan_refuse` in the n
    rows at x (rows across host tasks), as the GradientBoosting predict does.
    Called only for a forest whose list is not empty."""
    var first = List[Int32](length=1, fill=Int32(SHAP_IMP_NAN_NONE))
    var fp = first.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var rp = f.nan_refuse.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var nref = len(f.nan_refuse)
    var xp = F32P(unsafe_from_address=x)
    def _row(r: Int) {imm d, imm xp, imm rp, imm nref, imm fp}:
        shap_imp_nan_unit(r, d, xp, rp, nref, fp)
    _tasks_over(_row, n, nref)
    shap_imp_nan_refusal(Int(first[0]))


def _avg(f: ImportedForest) -> Float32:
    return Float32(f.n_trees() // f.per_iter) if f.average else Float32(0.0)


def _prepare_on(mut f: ImportedForest, model: Int, bg: Int, nb: Int, d: Int, ev_out: Int,
                meta_out: Int) raises -> _ImpShap:
    if d != f.n_features:
        raise Error("ValueError: TreeExplainer: the data has " + String(d) + " features; the model reads "
                    + String(f.n_features))
    if f.linear:
        # lane gbdt-gaps-1: a linear leaf is a function of the row, not one value: TreeSHAP does not apply
        raise Error("NotImplementedError: TreeExplainer: a LightGBM model with linear trees (linear_tree=True) is"
                    " not a sum of leaf values; tree SHAP values do not apply to it")
    var nt = f.n_trees()
    var nn = f.n_nodes()
    var k = f.n_groups
    var e = _ImpShap(model, d, k, nt, nn)
    var off = f.tree_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var feat = f.feat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var thr = f.thr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var left = f.left.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var right = f.right.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var flags = f.flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cat_off = f.cat_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cat_len = f.cat_len.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cats = f.cats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var value = f.value.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tgroup = f.tree_group.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tweight = f.tree_weight.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var base = f.base.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var parent = e.parent.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var slot = e.slot.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tscale = e.tscale.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var meta = e.meta.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var per = max(nn // max(nt, 1), 1)
    # one task per tree's nodes: tree t's feature marks are written by one task
    def _parent(t: Int) {imm off, imm nt, imm feat, imm left, imm right, imm d, imm parent, imm slot, imm meta}:
        for u in range(Int(off[unsafe_offset=t]), Int(off[unsafe_offset=t + 1])):
            shap_imp_parent_unit(u, off, nt, feat, left, right, d, parent, slot, meta)
    _tasks_over(_parent, nt, 16 * per)
    def _depth(u: Int) {imm off, imm nt, imm parent, imm meta}:
        shap_depth_unit(u, off, nt, parent, meta)
    _tasks_over(_depth, nn, 16 * per)
    def _slot(t: Int) {imm d, imm slot, imm meta}:
        shap_slot_unit(t, d, slot, meta)
    _tasks_over(_slot, nt, d)
    if nb > 0:
        if len(f.nan_refuse) > 0:
            # lane shap-gbdt-1: a GradientBoosting forest refuses a NaN its predict refuses
            _nan_check(f, bg, nb, d)
        var counts = List[Int32](length=max(nn, 1), fill=0)
        var cp = counts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var x = F32P(unsafe_from_address=bg)
        def _cover(u: Int) {imm nb, imm off, imm feat, imm thr, imm left, imm right, imm flags, imm cat_off,
                            imm cat_len, imm cats, imm x, imm d, imm cp, imm meta}:
            shap_imp_cover_unit(u, nb, off, feat, thr, left, right, flags, cat_off, cat_len, cats, x, d, cp, meta)
        _tasks_over(_cover, nt * nb, per)
        var cw = e.cover.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        def _cover32(g: Int) {imm cp, imm cw}:
            shap_imp_cover_f32_unit(g, cp, cw)
        _tasks_over(_cover32, nn, 1)
        _ = counts^
    else:
        if len(f.cover) != nn:
            raise Error("NotImplementedError: TreeExplainer: this model's file stores no node covers (XGBoost"
                        " sum_hessian, LightGBM internal_count and leaf_count); pass background data")
        e.cover = f.cover.copy()
    # taken after the branch: the copy above replaces the list
    var cover = e.cover.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var avg = _avg(f)
    def _scale(t: Int) {imm tweight, imm avg, imm tscale}:
        shap_imp_scale_unit(t, tweight, avg, tscale)
    _tasks_over(_scale, nt, 1)
    var part = List[Float32](length=max(nt, 1), fill=0.0)
    var pp = part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    def _part(t: Int) {imm off, imm feat, imm value, imm cover, imm tscale, imm pp}:
        shap_imp_ev_part_unit(t, off, feat, value, cover, tscale, pp)
    _tasks_over(_part, nt, per)
    var ev = F32P(unsafe_from_address=ev_out)
    def _fold(j: Int) {imm nt, imm tgroup, imm base, imm avg, imm pp, imm ev}:
        shap_imp_ev_fold_unit(j, nt, tgroup, base, avg, pp, ev)
    _tasks_over(_fold, k, nt)
    _ = part^
    for j in range(k):  # small-loop(outputs: the k expected values kept for the bias cells)
        e.ev[j] = ev[unsafe_offset=j]
    if e.meta[SHAP_META_BAD] != 0:
        raise Error("x_trees import shap: malformed tree (reason " + String(e.meta[SHAP_META_BAD]) + ")")
    var mo = I32P(unsafe_from_address=meta_out)
    for i in range(SHAP_META_WORDS):  # small-loop(three meta words)
        mo[unsafe_offset=i] = e.meta[i]
    return e^


def import_shap_prepare(model: Int, bg: Int, nb: Int, d: Int, ev_out: Int, meta_out: Int) raises -> Int:
    """Prepare TreeSHAP for the imported model `model` (a handle of this
    image's import registry): covers from the nb background rows at bg (nb >
    0) or the model's own (nb == 0); ev_out (Float32 n_outputs) = the
    expected value; meta_out (Int32 3) = [widest slot count, deepest leaf
    depth, 0]. Returns the explainer handle."""
    var reg = _IMPORT_HOST.get_or_create_ptr()
    var mi = reg[].find(model)
    var e = _prepare_on(reg[].entries[mi].f, model, bg, nb, d, ev_out, meta_out)
    var state = _IMPORT_SHAP_HOST.get_or_create_ptr()
    if state[].next_id == 9223372036854775807:
        raise Error("TreeExplainer handle space exhausted")
    e.id = state[].next_id
    state[].next_id += 1
    var handle = e.id
    state[].entries.append(e^)
    return handle


def _run_on(mut f: ImportedForest, mut e: _ImpShap, x: Int, dst: Int, n: Int, slots: Int, width: Int,
            inter: Bool, own: Bool = False) raises:
    """`own` (lane api-gaps-tab): dst in the model's own layout, n x k x (d + 1) [x (d + 1)] with the bias cells
    (xtrees/shap_imported.mojo `shap_imp_contrib_*`), chosen once per call; False is the explainer's layout."""
    var nt = e.n_trees
    var d = e.d
    var k = e.k
    if len(f.nan_refuse) > 0:
        # lane shap-gbdt-1: a GradientBoosting forest refuses a NaN its predict refuses
        _nan_check(f, x, n, d)
    var off = f.tree_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var feat = f.feat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var thr = f.thr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var left = f.left.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var right = f.right.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var flags = f.flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cat_off = f.cat_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cat_len = f.cat_len.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cats = f.cats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var value = f.value.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tgroup = f.tree_group.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var parent = e.parent.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var slot = e.slot.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cover = e.cover.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tscale = e.tscale.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var meta = e.meta.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dp = F32P(unsafe_from_address=dst)
    var sl = max(slots, 1)
    var per_row = nt * sl * ((1 + sl) if inter else 1)
    var rows = max(1, min(n, _BUF_FLOATS // per_row))
    var vbuf = List[Float32](length=max(rows * nt * sl, 1), fill=0.0)
    var ibuf = List[Float32](length=max(rows * nt * sl * sl, 1) if inter else 1, fill=0.0)
    var phi = List[Float32](length=max(n * d * k, 1) if inter else 1, fill=0.0)
    var vp = vbuf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ip = ibuf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pp = dp
    if inter:
        pp = phi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var per = max(e.n_nodes // max(nt, 1), 1)
    var r0 = 0
    while r0 < n:
        var rc = min(rows, n - r0)
        var xp = F32P(unsafe_from_address=x + r0 * d * 4)
        comptime for wi in range(6):
            comptime W = 8 << wi
            if width == W:
                if inter:
                    def _itree(u: Int) {imm rc, imm d, imm sl, imm off, imm feat, imm thr, imm left, imm right,
                                        imm flags, imm cat_off, imm cat_len, imm cats, imm value, imm parent,
                                        imm cover, imm tscale, imm slot, imm xp, imm vp, imm ip, imm meta}:
                        shap_imp_inter_tree_unit[W](u, rc, d, sl, off, feat, thr, left, right, flags, cat_off,
                                                    cat_len, cats, value, parent, cover, tscale, slot, xp, vp, ip,
                                                    meta)
                    _tasks_over(_itree, nt * rc, 64 * sl * per)
                else:
                    def _tree(u: Int) {imm rc, imm d, imm sl, imm off, imm feat, imm thr, imm left, imm right,
                                       imm flags, imm cat_off, imm cat_len, imm cats, imm value, imm parent,
                                       imm cover, imm tscale, imm slot, imm xp, imm vp, imm meta}:
                        shap_imp_tree_unit[W](u, rc, d, sl, off, feat, thr, left, right, flags, cat_off, cat_len,
                                              cats, value, parent, cover, tscale, slot, xp, vp, meta)
                    _tasks_over(_tree, nt * rc, 64 * per)
        if own and not inter:
            def _cfold(u: Int) {imm r0, imm rc, imm nt, imm d, imm k, imm sl, imm slot, imm tgroup, imm vp, imm dp}:
                shap_imp_contrib_fold_unit(u, r0, rc, nt, d, k, sl, slot, tgroup, vp, dp)
            _tasks_over(_cfold, d * k * rc, nt)
        else:
            def _fold(u: Int) {imm r0, imm rc, imm nt, imm d, imm k, imm sl, imm slot, imm tgroup, imm vp, imm pp}:
                shap_group_fold_unit(u, r0, rc, nt, d, k, sl, slot, tgroup, vp, pp)
            _tasks_over(_fold, d * k * rc, nt)
        if inter and own:
            def _cifold(u: Int) {imm r0, imm rc, imm nt, imm d, imm k, imm sl, imm slot, imm tgroup, imm ip,
                                 imm dp}:
                shap_imp_inter_contrib_fold_unit(u, r0, rc, nt, d, k, sl, slot, tgroup, ip, dp)
            _tasks_over(_cifold, d * d * k * rc, nt)
        elif inter:
            def _ifold(u: Int) {imm r0, imm rc, imm nt, imm d, imm k, imm sl, imm slot, imm tgroup, imm ip, imm dp}:
                shap_inter_fold_unit(u, r0, rc, nt, d, k, sl, slot, True, tgroup, ip, dp)
            _tasks_over(_ifold, d * d * k * rc, nt)
        r0 += rc
    if inter and own:
        def _cdiag(u: Int) {imm d, imm k, imm pp, imm dp}:
            shap_imp_inter_contrib_diag_unit(u, d, k, pp, dp)
        _tasks_over(_cdiag, n * d * k, d)
    elif inter:
        def _diag(u: Int) {imm d, imm k, imm pp, imm dp}:
            shap_inter_diag_unit(u, d, k, pp, dp)
        _tasks_over(_diag, n * d * k, d)
    if own:
        var evp = e.ev.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        def _bias(u: Int) {imm d, imm k, imm inter, imm evp, imm dp}:
            shap_imp_contrib_bias_unit(u, d, k, inter, evp, dp)
        _tasks_over(_bias, n * k, (2 * d + 1) if inter else 1)
    if e.meta[SHAP_META_BAD] != 0:
        raise Error("x_trees import shap: malformed tree (reason " + String(e.meta[SHAP_META_BAD]) + ")")
    _ = vbuf^
    _ = ibuf^
    _ = phi^


def _run(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int, inter: Bool, own: Bool = False) raises:
    var state = _IMPORT_SHAP_HOST.get_or_create_ptr()
    var i = state[].find(handle)
    var reg = _IMPORT_HOST.get_or_create_ptr()
    var mi = reg[].find(state[].entries[i].model)
    if n == 0:
        return
    _run_on(reg[].entries[mi].f, state[].entries[i], x, dst, n, slots, width, inter, own)


def import_shap_contribs(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int, inter: Bool) raises:
    """dst (Float32 n x k x (d + 1), or n x k x (d + 1) x (d + 1) when `inter`) = the contributions of the n rows
    at x in XGBoost's pred_contribs / pred_interactions layout (LightGBM's pred_contrib is the same words), the
    bias cells the expected value (lane api-gaps-tab)."""
    _run(handle, x, dst, n, slots, width, inter, True)


def import_shap_values(handle: Int, x: Int, phi: Int, n: Int, slots: Int, width: Int) raises:
    """phi (Float32 n x d x k) = the TreeSHAP values of the n rows at x."""
    _run(handle, x, phi, n, slots, width, False)


def import_shap_interactions(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int) raises:
    """dst (Float32 n x d x d x k) = the SHAP interaction values of the n rows at x."""
    _run(handle, x, dst, n, slots, width, True)


def import_shap_release(handle: Int) raises:
    var state = _IMPORT_SHAP_HOST.get_or_create_ptr()
    var i = state[].find(handle)
    var released = state[].entries.pop(i)
    _ = released^


def import_shap_release_model(handle: Int) raises:
    """`import_shap_release`, then the release of the explainer's model in
    this image's import registry (lane shap-gbdt-1: TreeExplainer over a
    GradientBoosting model loads the model's converted forest itself and
    owns it, so one release frees both)."""
    var state = _IMPORT_SHAP_HOST.get_or_create_ptr()
    var i = state[].find(handle)
    var released = state[].entries.pop(i)
    var model = released.model
    _ = released^
    import_release(model)
