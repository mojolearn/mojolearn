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
the two copies never meet.

THE REGISTRY LOCK (lane lock-device, 2026-12-09; core/registry_lock.mojo): as xtrees/tree_import_host.mojo's registry,
this one has its own lock for ONE registry step; the prepare and the runs work on leases (ArcPointer copies of the
explainer and of its model, `import_lease`), outside every lock. The two registry locks are never held together."""
from core.host_lanes import host_row_tasks
from core.host_parallel import host_parallelize
from core.shared_slot import SharedSlot
from core.registry_lock import RegistryLock, RegistryHold
from std.memory import ArcPointer
from xtrees.tree_import import ImportedForest, IMP_FORMAT_CATBOOST, IMP_CATBOOST_CATEGORICAL_SHAP
from xtrees.catboost_features import cb_project_host
from xtrees.tree_import_host import import_lease, _tasks_over
from xtrees.tree_import_units import U32P
from xtrees.shap import (
    F32P, I32P, SHAP_META_BAD, SHAP_META_DEPTH, SHAP_META_SLOTS, SHAP_META_WORDS, shap_depth_unit, shap_slot_unit,
    shap_group_fold_unit, shap_inter_fold_unit, shap_inter_diag_unit,
)
from xtrees.shap_imported import (
    shap_imp_parent_unit, shap_imp_cover_unit, shap_imp_cover_f32_unit, shap_imp_scale_unit, shap_imp_ev_part_unit,
    shap_imp_ev_fold_unit, shap_imp_tree_unit, shap_imp_inter_tree_unit, shap_imp_contrib_fold_unit,
    shap_imp_inter_contrib_fold_unit, shap_imp_inter_contrib_diag_unit, shap_imp_contrib_bias_unit,
    shap_imp_class_spread_unit, SHAP_IMP_RULE_SOURCE, SHAP_IMP_RULE_CATBOOST, SHAP_IMP_RULE_CB_SPLIT,
)
# lane shap-gbdt-1: the NaN refusal of a GradientBoosting forest, and the release of a forest the explainer loaded
from xtrees.shap_imported import SHAP_IMP_NAN_NONE, shap_imp_nan_unit, shap_imp_nan_refusal
from xtrees.tree_import_host import import_release

comptime _BUF_FLOATS = 32 * 1024 * 1024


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
    #: lane cxc-catboost: the decision rule (xtrees/shap_imported.mojo SHAP_IMP_RULE_*), the slot table's width
    #: (d, or the combination classes under SHAP_IMP_RULE_CB_SPLIT) and the row stride of the matrix the walks
    #: read (d, or the prepared width)
    var rule: Int
    var sd: Int
    var xd: Int

    def __init__(out self, model: Int, d: Int, k: Int, n_trees: Int, n_nodes: Int, rule: Int, sd: Int, xd: Int):
        self.id = 0
        self.model = model
        self.d = d
        self.k = k
        self.n_trees = n_trees
        self.n_nodes = n_nodes
        self.rule = rule
        self.sd = sd
        self.xd = xd
        self.parent = List[Int32](length=max(n_nodes, 1), fill=-1)
        self.slot = List[Int32](length=max(n_trees * sd, 1), fill=0)
        self.cover = List[Float32](length=max(n_nodes, 1), fill=0.0)
        self.tscale = List[Float32](length=max(n_trees, 1), fill=0.0)
        self.meta = List[Int32](length=SHAP_META_WORDS, fill=0)
        self.ev = List[Float32](length=max(k, 1), fill=0.0)


struct _ImpShapRegistry(Defaultable, Movable):
    var lock: RegistryLock
    var entries: Dict[Int, ArcPointer[_ImpShap]]
    var next_id: Int

    def __init__(out self):
        self.lock = RegistryLock()
        self.entries = Dict[Int, ArcPointer[_ImpShap]]()
        self.next_id = 1


# V2 (lane lock-device): the lock and the ArcPointer entries; V3 (lane cxc-catboost): the rule, slot width and row
# stride in each entry. Name and version move together.
comptime _IMPORT_SHAP_HOST = SharedSlot[_ImpShapRegistry, "MojolearnTreesImportShapHostV3", 3]


def _shap_lease(handle: Int) raises -> ArcPointer[_ImpShap]:
    """One locked step: a counted copy of explainer `handle` (worked on outside the lock)."""
    var state = _IMPORT_SHAP_HOST.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if handle not in state[].entries:
        hold.give()
        raise Error("unknown or released TreeExplainer handle of an imported model")
    var lease = state[].entries[handle].copy()
    hold.give()
    return lease^


def _shap_pop(handle: Int) raises -> ArcPointer[_ImpShap]:
    """One locked step: explainer `handle` taken out of the registry (freed by the caller, outside the lock)."""
    var state = _IMPORT_SHAP_HOST.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if handle not in state[].entries:
        hold.give()
        raise Error("unknown or released TreeExplainer handle of an imported model")
    var released = state[].entries.pop(handle)
    hold.give()
    return released^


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


def _cover_pass[CB: Int](nb: Int, nt: Int, per: Int, off: I32P, feat: I32P, thr: F32P, left: I32P, right: I32P,
                         flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P, x: F32P, xd: Int, cp: I32P,
                         meta: I32P):
    """The background counts (tree x background row) under the model's decision rule (lane cxc-catboost: one
    instantiation per rule, chosen once per prepare)."""
    def _cover(u: Int) {imm nb, imm off, imm feat, imm thr, imm left, imm right, imm flags, imm cat_off,
                        imm cat_len, imm cats, imm x, imm xd, imm cp, imm meta}:
        shap_imp_cover_unit[CB](u, nb, off, feat, thr, left, right, flags, cat_off, cat_len, cats, x, xd, cp, meta)
    _tasks_over(_cover, nt * nb, per)


def _tree_pass[W: Int, CB: Int](rc: Int, d: Int, xd: Int, sl: Int, nt: Int, per: Int, off: I32P, feat: I32P,
                                sfeat: I32P, thr: F32P, left: I32P, right: I32P, flags: I32P, cat_off: I32P,
                                cat_len: I32P, cats: U32P, value: F32P, parent: I32P, cover: F32P, tscale: F32P,
                                slot: I32P, xp: F32P, vp: F32P, meta: I32P):
    """One row chunk's SHAP value cells (tree x row) under the model's rule and path width (lane cxc-catboost: one
    instantiation per rule, chosen once per call)."""
    def _tree(u: Int) {imm rc, imm d, imm xd, imm sl, imm off, imm feat, imm sfeat, imm thr, imm left, imm right,
                       imm flags, imm cat_off, imm cat_len, imm cats, imm value, imm parent, imm cover, imm tscale,
                       imm slot, imm xp, imm vp, imm meta}:
        shap_imp_tree_unit[W, CB](u, rc, d, xd, sl, off, feat, sfeat, thr, left, right, flags, cat_off, cat_len, cats,
                                  value, parent, cover, tscale, slot, xp, vp, meta)
    _tasks_over(_tree, nt * rc, 64 * per)


def _inter_pass[W: Int, CB: Int](rc: Int, d: Int, sl: Int, nt: Int, per: Int, off: I32P, feat: I32P, thr: F32P,
                                 left: I32P, right: I32P, flags: I32P, cat_off: I32P, cat_len: I32P, cats: U32P,
                                 value: F32P, parent: I32P, cover: F32P, tscale: F32P, slot: I32P, xp: F32P, vp: F32P,
                                 ip: F32P, meta: I32P):
    """One row chunk's SHAP value and interaction cells (tree x row); CB is SHAP_IMP_RULE_SOURCE or
    SHAP_IMP_RULE_CATBOOST."""
    def _itree(u: Int) {imm rc, imm d, imm sl, imm off, imm feat, imm thr, imm left, imm right, imm flags,
                        imm cat_off, imm cat_len, imm cats, imm value, imm parent, imm cover, imm tscale, imm slot,
                        imm xp, imm vp, imm ip, imm meta}:
        shap_imp_inter_tree_unit[W, CB](u, rc, d, sl, off, feat, thr, left, right, flags, cat_off, cat_len, cats,
                                        value, parent, cover, tscale, slot, xp, vp, ip, meta)
    _tasks_over(_itree, nt * rc, 64 * sl * per)


def _avg(f: ImportedForest) -> Float32:
    return Float32(f.n_trees() // f.per_iter) if f.average else Float32(0.0)


def _prepare_on(mut f: ImportedForest, model: Int, bg: Int, nb: Int, d: Int, ev_out: Int,
                meta_out: Int) raises -> _ImpShap:
    if d != f.n_features:
        raise Error("ValueError: TreeExplainer: the data has " + String(d) + " features; the model reads "
                    + String(f.n_features))
    # lane cxc-catboost: a CatBoost model's tree weights are its scale and its bases its biases, rounded once to
    # float32 at load (xtrees/tree_import.mojo `catboost_load`); its splits take the scorers' own decision on the raw
    # input (SHAP_IMP_RULE_CATBOOST). With one-hot or CTR splits the walks read the prepared matrix (the input's
    # columns, then one column per one-hot value and per CTR: xtrees/catboost_features.mojo `cb_project_host`) and a
    # split's path identity is its combination class (SHAP_IMP_RULE_CB_SPLIT; was refused by lane cxb-catboost).
    var rule = SHAP_IMP_RULE_SOURCE
    if f.format == IMP_FORMAT_CATBOOST:
        rule = SHAP_IMP_RULE_CB_SPLIT if f.has_cat else SHAP_IMP_RULE_CATBOOST
    if f.shap_refusal.byte_length() > 0:
        raise Error(f.shap_refusal)
    if f.linear:
        # lane gbdt-gaps-1: a linear leaf is a function of the row, not one value: TreeSHAP does not apply
        raise Error("NotImplementedError: TreeExplainer: a LightGBM model with linear trees (linear_tree=True) is"
                    " not a sum of leaf values; tree SHAP values do not apply to it")
    var nt = f.n_trees()
    var nn = f.n_nodes()
    var k = f.n_groups
    var split = rule == SHAP_IMP_RULE_CB_SPLIT
    var sd = f.shap_classes if split else d
    var xd = f.prediction_width() if split else d
    var e = _ImpShap(model, d, k, nt, nn, rule, sd, xd)
    var off = f.tree_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var feat = f.feat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    # the path identity of each split: its combination class under SHAP_IMP_RULE_CB_SPLIT, else its column
    var sfeat = f.shap_feat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]() if split else feat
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
    # the marks and slots are over the split identities (sfeat, sd); every other unit reads the decision column
    def _parent(t: Int) {imm off, imm nt, imm sfeat, imm left, imm right, imm sd, imm parent, imm slot, imm meta}:
        for u in range(Int(off[unsafe_offset=t]), Int(off[unsafe_offset=t + 1])):
            shap_imp_parent_unit(u, off, nt, sfeat, left, right, sd, parent, slot, meta)
    _tasks_over(_parent, nt, 16 * per)
    def _depth(u: Int) {imm off, imm nt, imm parent, imm meta}:
        shap_depth_unit(u, off, nt, parent, meta)
    _tasks_over(_depth, nn, 16 * per)
    def _slot(t: Int) {imm sd, imm slot, imm meta}:
        shap_slot_unit(t, sd, slot, meta)
    _tasks_over(_slot, nt, max(sd, 1))
    if nb > 0:
        if len(f.nan_refuse) > 0:
            # lane shap-gbdt-1: a GradientBoosting forest refuses a NaN its predict refuses
            _nan_check(f, bg, nb, d)
        var counts = List[Int32](length=max(nn, 1), fill=0)
        var cp = counts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var x = F32P(unsafe_from_address=bg)
        var prepared = List[Float32]()
        if split:
            # the background's prepared matrix (its categories as the float32 codes TreeExplainer's data carries)
            prepared = cb_project_host(f.catboost_features, bg, nb, d, 0, 0, 0)
            x = prepared.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if rule == SHAP_IMP_RULE_CB_SPLIT:
            _cover_pass[SHAP_IMP_RULE_CB_SPLIT](nb, nt, per, off, feat, thr, left, right, flags, cat_off, cat_len,
                                                cats, x, xd, cp, meta)
        elif rule == SHAP_IMP_RULE_CATBOOST:
            _cover_pass[SHAP_IMP_RULE_CATBOOST](nb, nt, per, off, feat, thr, left, right, flags, cat_off, cat_len,
                                                cats, x, xd, cp, meta)
        else:
            _cover_pass[SHAP_IMP_RULE_SOURCE](nb, nt, per, off, feat, thr, left, right, flags, cat_off, cat_len,
                                              cats, x, xd, cp, meta)
        _ = prepared^  # read by the walks above
        var cw = e.cover.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        def _cover32(g: Int) {imm cp, imm cw}:
            shap_imp_cover_f32_unit(g, cp, cw)
        _tasks_over(_cover32, nn, 1)
        _ = counts^
    else:
        if len(f.cover) != nn:
            raise Error("NotImplementedError: TreeExplainer: this model's file stores no node covers (XGBoost"
                        " sum_hessian, LightGBM internal_count and leaf_count, CatBoost leaf_weights); pass background data")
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
    var model_lease = import_lease(model)
    var e = _prepare_on(model_lease[], model, bg, nb, d, ev_out, meta_out)
    _ = model_lease^  # the forest lives through the prepare
    var lease = ArcPointer[_ImpShap](e^)
    var state = _IMPORT_SHAP_HOST.get_or_create_ptr()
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


def _run_on(mut f: ImportedForest, mut e: _ImpShap, x: Int, dst: Int, n: Int, slots: Int, width: Int,
            inter: Bool, own: Bool = False, keys_addr: Int = 0, info_addr: Int = 0, keyed: Int = 0) raises:
    """`own` (lane api-gaps-tab): dst in the model's own layout, n x k x (d + 1) [x (d + 1)] with the bias cells
    (xtrees/shap_imported.mojo `shap_imp_contrib_*`), chosen once per call; False is the explainer's layout.
    keys_addr / info_addr / keyed (lane cxc-catboost): a CatBoost model's category keys, as predict takes them."""
    var nt = e.n_trees
    var d = e.d
    var k = e.k
    var rule = e.rule
    var split = rule == SHAP_IMP_RULE_CB_SPLIT
    if split and inter:
        raise Error(IMP_CATBOOST_CATEGORICAL_SHAP)
    if len(f.nan_refuse) > 0:
        # lane shap-gbdt-1: a GradientBoosting forest refuses a NaN its predict refuses
        _nan_check(f, x, n, d)
    # lane cxc-catboost: one-hot and CTR splits read the prepared matrix (n x xd), made once per call as predict
    # makes it (an invalid category is refused here, before dst is written); the class values fold into phic
    # (n x nc x k) and are spread to the input columns at the end
    var xd = e.xd
    var sd = e.sd
    var prepared = List[Float32]()
    var xbase = x
    if split:
        prepared = cb_project_host(f.catboost_features, x, n, d, keys_addr, info_addr, keyed)
        xbase = Int(prepared.unsafe_ptr())
    var phic = List[Float32](length=max(n * sd * k, 1) if split else 1, fill=0.0)
    var cp = phic.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var off = f.tree_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var feat = f.feat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sfeat = f.shap_feat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]() if split else feat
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
        var xp = F32P(unsafe_from_address=xbase + r0 * xd * 4)
        comptime for wi in range(6):
            comptime W = 8 << wi
            if width == W:
                if inter and rule == SHAP_IMP_RULE_CATBOOST:
                    _inter_pass[W, SHAP_IMP_RULE_CATBOOST](rc, d, sl, nt, per, off, feat, thr, left, right, flags,
                                                           cat_off, cat_len, cats, value, parent, cover, tscale,
                                                           slot, xp, vp, ip, meta)
                elif inter:
                    _inter_pass[W, SHAP_IMP_RULE_SOURCE](rc, d, sl, nt, per, off, feat, thr, left, right, flags,
                                                         cat_off, cat_len, cats, value, parent, cover, tscale, slot,
                                                         xp, vp, ip, meta)
                elif split:
                    _tree_pass[W, SHAP_IMP_RULE_CB_SPLIT](rc, sd, xd, sl, nt, per, off, feat, sfeat, thr, left,
                                                          right, flags, cat_off, cat_len, cats, value, parent,
                                                          cover, tscale, slot, xp, vp, meta)
                elif rule == SHAP_IMP_RULE_CATBOOST:
                    _tree_pass[W, SHAP_IMP_RULE_CATBOOST](rc, d, xd, sl, nt, per, off, feat, sfeat, thr, left,
                                                          right, flags, cat_off, cat_len, cats, value, parent,
                                                          cover, tscale, slot, xp, vp, meta)
                else:
                    _tree_pass[W, SHAP_IMP_RULE_SOURCE](rc, d, xd, sl, nt, per, off, feat, sfeat, thr, left, right,
                                                        flags, cat_off, cat_len, cats, value, parent, cover, tscale,
                                                        slot, xp, vp, meta)
        if split:
            # the class values of this chunk: `shap_group_fold_unit` over the class slots (width sd) into phic
            def _sfold(u: Int) {imm r0, imm rc, imm nt, imm sd, imm k, imm sl, imm slot, imm tgroup, imm vp, imm cp}:
                shap_group_fold_unit(u, r0, rc, nt, sd, k, sl, slot, tgroup, vp, cp)
            _tasks_over(_sfold, sd * k * rc, nt)
        elif own and not inter:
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
    if split:
        # the classes to the input columns (CatBoost's equal split), into the requested layout
        var nc = sd
        var foff = f.shap_feat_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var fcls = f.shap_feat_cls.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var coff = f.shap_cls_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        def _spread(u: Int) {imm d, imm k, imm nc, imm own, imm foff, imm fcls, imm coff, imm cp, imm dp}:
            shap_imp_class_spread_unit(u, d, k, nc, own, foff, fcls, coff, cp, dp)
        _tasks_over(_spread, n * d * k, 4)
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
    _ = phic^
    _ = prepared^  # the walks read it through xbase


def _run(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int, inter: Bool, own: Bool = False,
         keys_addr: Int = 0, info_addr: Int = 0, keyed: Int = 0) raises:
    var lease = _shap_lease(handle)
    var model_lease = import_lease(lease[].model)
    if n == 0:
        return
    _run_on(model_lease[], lease[], x, dst, n, slots, width, inter, own, keys_addr, info_addr, keyed)
    _ = model_lease^  # the forest and the explainer live through the run
    _ = lease^


def import_shap_contribs(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int, inter: Bool,
                         keys_addr: Int = 0, info_addr: Int = 0, keyed: Int = 0) raises:
    """dst (Float32 n x k x (d + 1), or n x k x (d + 1) x (d + 1) when `inter`) = the contributions of the n rows
    at x in XGBoost's pred_contribs / pred_interactions layout (LightGBM's pred_contrib is the same words), the
    bias cells the expected value (lane api-gaps-tab). keys_addr / info_addr / keyed: a CatBoost model's category
    keys, as predict takes them (lane cxc-catboost)."""
    _run(handle, x, dst, n, slots, width, inter, True, keys_addr, info_addr, keyed)


def import_shap_values(handle: Int, x: Int, phi: Int, n: Int, slots: Int, width: Int) raises:
    """phi (Float32 n x d x k) = the TreeSHAP values of the n rows at x."""
    _run(handle, x, phi, n, slots, width, False)


def import_shap_interactions(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int) raises:
    """dst (Float32 n x d x d x k) = the SHAP interaction values of the n rows at x."""
    _run(handle, x, dst, n, slots, width, True)


def import_shap_release(handle: Int) raises:
    var released = _shap_pop(handle)
    _ = released^


def import_shap_release_model(handle: Int) raises:
    """`import_shap_release`, then the release of the explainer's model in
    this image's import registry (lane shap-gbdt-1: TreeExplainer over a
    GradientBoosting model loads the model's converted forest itself and
    owns it, so one release frees both)."""
    var released = _shap_pop(handle)
    var model = released[].model
    _ = released^
    import_release(model)
