# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Imported tree models on the host, for the CPU-only binding
(bindings/_mojolearn_x_trees_host.mojo) and the CPU verification column: the
units of xtrees/tree_import_units.mojo split over host tasks (lane
gbdt-import-1). Every unit writes its own cells, so the task count moves no
bit. GPU installs never import this file.

MODULE STATE: one registry (`_IMPORT_HOST`, a SharedSlot) of the models
loaded through this image, keyed by monotonic handles. Only this image's
entries write it (load, release) and read it (predict); the GPU image
(xtrees/tree_import_device.mojo) holds its own registry under another slot
name, and a handle is always used with the table whose load returned it (the
door keeps the entries it loaded with), so two copies are safe.

THE REGISTRY LOCK (lane lock-device, 2026-12-09; core/registry_lock.mojo): the registry has its own lock, held for ONE
registry step (an insert, a pop, the copy of a lease); the parse, the predict walk and the free run outside it, on the
lease (an ArcPointer copy of the entry's forest: a release on another thread drops only the registry's reference).
Before: no lock (the GIL, then the core's process lock), and a predict held `entries[i]` by reference across its walk
while another thread's load could grow the list under it."""
from core.host_lanes import host_row_tasks
from core.host_parallel import host_parallelize
from core.shared_slot import SharedSlot
from core.registry_lock import RegistryLock, RegistryHold
from std.memory import ArcPointer, bitcast
from xtrees.catboost_features import cb_project_host
from xtrees.catboost_predict import U64P, catboost_margin_unit, catboost_leaf_unit
from xtrees.tree_import import ImportedForest, imported_forest_read, IMP_OBJ_ARGMAX, IMP_OBJ_IDENTITY, IMP_FORMAT_LIGHTGBM, IMP_FORMAT_CATBOOST
from xtrees.tree_import_units import F32P, I32P, U32P, imp_margin_unit, imp_margin_ff_unit, imp_margin_ff_linear_unit, imp_transform_unit, imp_leaf_unit
from xtrees.tree_import import flat_forest_load
from xtrees.tree_import_units import imp_linear_unit, imp_linear_contrib_unit
from xtrees.tree_import_kinds import (
    IMP_KIND_MARGIN, IMP_KIND_OUTPUT, IMP_KIND_LEAF, IMP_KIND_CONTRIB, IMP_KIND_INTERACTION, imp_check_range,
    imp_check_linear,
)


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


struct _ImportHostRegistry(Defaultable, Movable):
    var lock: RegistryLock
    var entries: Dict[Int, ArcPointer[ImportedForest]]
    var next_id: Int

    def __init__(out self):
        self.lock = RegistryLock()
        self.entries = Dict[Int, ArcPointer[ImportedForest]]()
        self.next_id = 1


# V3 includes the categorical projections in each imported forest held by the registry; V4 (lane cxb-catboost) the
# stored class labels (`ImportedForest.class_labels`, `class_labels_text`); V5 (lane cxc-catboost) TreeSHAP's split
# identities and class tables (`ImportedForest.shap_feat` ...); V6 (lane w1060) the linear booster's weights and the
# copies of a tree (`ImportedForest.coef`, `leaf_step`). Name and version move together.
comptime _IMPORT_HOST = SharedSlot[_ImportHostRegistry, "MojolearnTreesImportHostV6", 6]


def import_lease(handle: Int) raises -> ArcPointer[ImportedForest]:
    """One locked step: a counted copy of `handle`'s forest (the caller works on it outside the lock and names it
    again after its last read)."""
    var state = _IMPORT_HOST.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if handle not in state[].entries:
        hold.give()
        raise Error("unknown or released imported tree model handle")
    var lease = state[].entries[handle].copy()
    hold.give()
    return lease^


def import_load(source: String, is_path: Bool, format: Int, meta_out: Int) raises -> Int:
    """Parse the model, keep it under a new handle, write its meta words."""
    return import_keep(imported_forest_read(source, is_path, format), meta_out)


def import_flat(forest: List[Int], scales: Int, cover: Int, base: Int, n_trees: Int, n_nodes: Int, k: Int, d: Int,
                meta_out: Int) raises -> Int:
    """One of this library's flat forests (xtrees/tree_import.mojo `flat_forest_load`) kept as a loaded model is."""
    return import_keep(flat_forest_load(forest, scales, cover, base, n_trees, n_nodes, k, d), meta_out)


def import_keep(var f: ImportedForest, meta_out: Int) raises -> Int:
    f.meta_words(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=meta_out))
    var lease = ArcPointer[ImportedForest](f^)
    var state = _IMPORT_HOST.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if state[].next_id == 9223372036854775807:
        hold.give()
        raise Error("imported tree model handle space exhausted")
    var handle = state[].next_id
    state[].next_id += 1
    state[].entries[handle] = lease^
    hold.give()
    return handle


def import_objective(handle: Int) raises -> String:
    var lease = import_lease(handle)
    var name = lease[].objective_name
    _ = lease^
    return name^


def import_feature_names(handle: Int) raises -> List[String]:
    """The feature names the model file stores (lane gbdt-gaps-1); empty when it stores none."""
    var lease = import_lease(handle)
    var names = lease[].feature_names.copy()
    _ = lease^
    return names^


def import_class_labels(handle: Int, mut text: Bool) raises -> List[Int64]:
    """The class labels the model file stores (lane cxb-catboost; CatBoost only), empty for the labels
    0 .. n_classes - 1; `text` is set when they are strings (then the list is empty) or numbers of which one is not an
    integer (then the list holds their float64 bits)."""
    var lease = import_lease(handle)
    var labels = lease[].class_labels.copy()
    text = lease[].class_labels_text
    _ = lease^
    return labels^


def import_class_label_texts(handle: Int) raises -> List[String]:
    """The stored class labels as text when they are strings or non-integral numbers (lane cxc-catboost; CatBoost
    only), empty otherwise."""
    var lease = import_lease(handle)
    var texts = lease[].class_label_texts.copy()
    _ = lease^
    return texts^


def import_release(handle: Int) raises:
    var state = _IMPORT_HOST.get_or_create_ptr()
    var hold = RegistryHold(state[].lock.at())
    if handle not in state[].entries:
        hold.give()
        raise Error("unknown or released imported tree model handle")
    var released = state[].entries.pop(handle)
    hold.give()
    # the forest is freed here, after the registry step, when the last lease drops
    _ = released^


def import_predict(handle: Int, x_addr: Int, dst_addr: Int, n: Int, d: Int, kind: Int, t0: Int, t1: Int,
                   missing: Float32, missing_set: Bool, keys_addr: Int = 0, info_addr: Int = 0, keyed: Int = 0) raises:
    """kind IMP_KIND_MARGIN: dst = n x k margins; IMP_KIND_OUTPUT: n x k
    transformed (n for ARGMAX); IMP_KIND_LEAF: Int32 n x (t1 - t0) leaf ids."""
    var lease = import_lease(handle)
    _predict_on(lease[], x_addr, dst_addr, n, d, kind, t0, t1, missing, missing_set, keys_addr, info_addr, keyed)
    _ = lease^  # the forest lives through the walk


def _linear_on(mut f: ImportedForest, x_addr: Int, dst_addr: Int, n: Int, d: Int, kind: Int, missing: Float32,
               missing_set: Bool) raises:
    """A linear booster's margins, outputs or contributions (IMP_KIND_CONTRIB / _INTERACTION: XGBoost's layout), one
    unit a (row, output) or a cell, split over host tasks."""
    imp_check_linear(f.n_features, n, d, kind)
    if n == 0:
        return
    var x = F32P(unsafe_from_address=x_addr)
    var dst = F32P(unsafe_from_address=dst_addr)
    var nf = f.n_features
    var k = f.n_groups
    var coef = f.coef.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var base = f.base.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if kind == IMP_KIND_CONTRIB or kind == IMP_KIND_INTERACTION:
        var inter = kind == IMP_KIND_INTERACTION
        def _cell(u: Int) {imm d, imm nf, imm k, imm inter, imm x, imm missing, imm missing_set, imm coef, imm base,
                           imm dst}:
            imp_linear_contrib_unit(u, d, nf, k, inter, x, missing, missing_set, coef, base, dst)
        _tasks_over(_cell, n * k * (nf + 1) * ((nf + 1) if inter else 1), 1)
        return
    var to_margin = kind == IMP_KIND_MARGIN or f.objective == IMP_OBJ_IDENTITY
    var scratch = List[Float32](length=1 if to_margin else n * k, fill=0.0)
    var margin = dst if to_margin else scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    def _margin(u: Int) {imm d, imm nf, imm k, imm x, imm missing, imm missing_set, imm coef, imm base, imm margin}:
        imp_linear_unit(u, d, nf, k, x, missing, missing_set, coef, base, margin)
    _tasks_over(_margin, n * k, nf)
    if not to_margin:
        var objective = f.objective
        var scale = f.scale
        def _out(r: Int) {imm k, imm objective, imm scale, imm margin, imm dst}:
            imp_transform_unit(r, k, objective, scale, margin, dst)
        _tasks_over(_out, n, 16 * k)
    _ = scratch^


def _predict_on(mut f: ImportedForest, x_addr: Int, dst_addr: Int, n: Int, var d: Int, kind: Int, t0: Int, t1: Int,
                missing: Float32, missing_set: Bool, keys_addr: Int = 0, info_addr: Int = 0, keyed: Int = 0) raises:
    if f.gblinear:
        _linear_on(f, x_addr, dst_addr, n, d, kind, missing, missing_set)
        return
    imp_check_range(f.n_trees(), f.per_iter, f.n_features, n, d, kind, t0, t1)
    if n == 0:
        return
    var x = F32P(unsafe_from_address=x_addr)
    var projected = List[Float32]()
    if f.format == IMP_FORMAT_CATBOOST and (f.prediction_width() != f.n_features or keyed):
        projected = cb_project_host(f.catboost_features, x_addr, n, d, keys_addr, info_addr, keyed)
        d = f.prediction_width()
        x = projected.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var off = f.tree_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var feat = f.feat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var thr = f.thr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var left = f.left.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var right = f.right.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var flags = f.flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cat_off = f.cat_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cat_len = f.cat_len.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cats = f.cats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var nodes_per_tree = max(f.n_nodes() // max(f.n_trees(), 1), 1)
    if kind == IMP_KIND_LEAF:
        var nt = t1 - t0
        var leaf_id = f.leaf_id.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var dst = I32P(unsafe_from_address=dst_addr)
        if f.format == IMP_FORMAT_CATBOOST:
            var groups = f.per_iter
            var count = nt // groups
            def _cb_leaf(u: Int) {imm d, imm count, imm t0, imm groups, imm x, imm off, imm feat, imm thr,
                                  imm left, imm right, imm flags, imm leaf_id, imm dst}:
                catboost_leaf_unit(u, d, count, t0, groups, x, off, feat, thr, left, right, flags, leaf_id, dst)
            _tasks_over(_cb_leaf, n * count, nodes_per_tree)
            _ = projected^
            return
        if f.leaf_step > 1:
            # a tree of several outputs is held once an output: one leaf id a tree of the file
            var step = f.leaf_step
            var count = nt // step
            def _step_leaf(u: Int) {imm d, imm count, imm step, imm t0, imm x, imm missing, imm missing_set, imm off,
                                    imm feat, imm thr, imm left, imm right, imm flags, imm leaf_id, imm cat_off,
                                    imm cat_len, imm cats, imm dst}:
                imp_leaf_unit[True](u, d, count, t0, x, missing, missing_set, off, feat, thr, left, right, flags,
                                    leaf_id, cat_off, cat_len, cats, dst, step)
            _tasks_over(_step_leaf, n * count, nodes_per_tree)
            return
        def _leaf(u: Int) {imm d, imm nt, imm t0, imm x, imm missing, imm missing_set, imm off, imm feat, imm thr,
                           imm left, imm right, imm flags, imm leaf_id, imm cat_off, imm cat_len, imm cats, imm dst}:
            imp_leaf_unit(u, d, nt, t0, x, missing, missing_set, off, feat, thr, left, right, flags, leaf_id,
                          cat_off, cat_len, cats, dst)
        _tasks_over(_leaf, n * nt, nodes_per_tree)
        return
    var k = f.n_groups
    var avg = Float32(0.0)
    if f.average:
        avg = Float32((t1 - t0) // f.per_iter)
    var base = f.base.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tgroup = f.tree_group.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tweight = f.tree_weight.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var value = f.value.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var to_margin = kind == IMP_KIND_MARGIN or f.objective == IMP_OBJ_IDENTITY
    var scratch = List[Float32](length=1 if to_margin else n * k, fill=0.0)
    var margin = F32P(unsafe_from_address=dst_addr) if to_margin else scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if f.format == IMP_FORMAT_CATBOOST:
        var leaves = f.catboost_leaf_bits.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var bias = U64P(unsafe_from_address=Int(f.catboost_bias.unsafe_ptr()))
        var scale_bits = bitcast[DType.uint64](f.catboost_scale)
        def _cb_margin(u: Int) {imm d, imm k, imm t0, imm t1, imm x, imm off, imm feat, imm thr, imm left,
                                imm right, imm flags, imm leaves, imm scale_bits, imm bias, imm margin}:
            catboost_margin_unit(u, d, k, t0, t1, x, off, feat, thr, left, right, flags, leaves, scale_bits, bias, margin)
        _tasks_over(_cb_margin, n * k, max((t1 - t0) // k, 1) * nodes_per_tree)
    elif f.format == IMP_FORMAT_LIGHTGBM and f.linear:
        # LightGBM linear trees (lane gbdt-gaps-1): the leaf models, chosen
        # once per call (a model without linear trees takes the branch below)
        var value_lo = f.value_lo.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var lin_off = f.lin_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var lin_len = f.lin_len.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var lin_feat = f.lin_feat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var lin_hi = f.lin_hi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var lin_lo = f.lin_lo.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        def _margin_lin(u: Int) {imm d, imm k, imm t0, imm t1, imm avg, imm x, imm base, imm tgroup, imm off,
                                 imm feat, imm thr, imm left, imm right, imm flags, imm value, imm value_lo,
                                 imm cat_off, imm cat_len, imm cats, imm lin_off, imm lin_len, imm lin_feat,
                                 imm lin_hi, imm lin_lo, imm margin}:
            imp_margin_ff_linear_unit(u, d, k, t0, t1, avg, x, base, tgroup, off, feat, thr, left, right, flags,
                                      value, value_lo, cat_off, cat_len, cats, lin_off, lin_len, lin_feat, lin_hi,
                                      lin_lo, margin)
        _tasks_over(_margin_lin, n * k, max((t1 - t0) // k, 1) * nodes_per_tree)
    elif f.format == IMP_FORMAT_LIGHTGBM:
        # LightGBM's double leaves: the float-float sum (lane shap-interact-1),
        # chosen once per call
        var value_lo = f.value_lo.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        def _margin_ff(u: Int) {imm d, imm k, imm t0, imm t1, imm avg, imm x, imm base, imm tgroup, imm off,
                                imm feat, imm thr, imm left, imm right, imm flags, imm value, imm value_lo,
                                imm cat_off, imm cat_len, imm cats, imm margin}:
            imp_margin_ff_unit(u, d, k, t0, t1, avg, x, base, tgroup, off, feat, thr, left, right, flags, value,
                               value_lo, cat_off, cat_len, cats, margin)
        _tasks_over(_margin_ff, n * k, max((t1 - t0) // k, 1) * nodes_per_tree)
    else:
        def _margin(u: Int) {imm d, imm k, imm t0, imm t1, imm avg, imm x, imm missing, imm missing_set, imm base,
                             imm tgroup, imm tweight, imm off, imm feat, imm thr, imm left, imm right, imm flags,
                             imm value, imm cat_off, imm cat_len, imm cats, imm margin}:
            imp_margin_unit(u, d, k, t0, t1, avg, x, missing, missing_set, base, tgroup, tweight, off, feat, thr,
                            left, right, flags, value, cat_off, cat_len, cats, margin)
        _tasks_over(_margin, n * k, max((t1 - t0) // k, 1) * nodes_per_tree)
    _ = projected^  # the workers finished reading its address
    if not to_margin:
        var objective = f.objective
        var scale = f.scale
        var dst = F32P(unsafe_from_address=dst_addr)
        def _out(r: Int) {imm k, imm objective, imm scale, imm margin, imm dst}:
            imp_transform_unit(r, k, objective, scale, margin, dst)
        _tasks_over(_out, n, 16 * k)
    _ = scratch^
