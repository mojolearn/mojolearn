# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the estimators' `score()`: the R^2 and accuracy entries
and the native R^2 table (release family shared).

These left `bindings/_mojolearn_metrics.mojo` for this binding (lane
metrics-split-1, 2026-11-28). Every estimator family's hub pass imports
`python/mojolearn/_metrics_common.py`, which connected the whole metrics
binding (all the metric functions' kernels) because an estimator's `score`
reads four of its entries and the R^2 table it published; so every estimator
lane loaded it and an edit to any metric function re-recorded every lane. Now
the score tables connect this binding, and the metric functions alone load
`_mojolearn_metrics`.

WHAT IS HERE, all of it executed by an estimator's `score` path:
  * `r2_score`, `r2_score_weighted`: the label door's and the tree doors' R^2
    (bindings/classical_labels_door.mojo `labels_r2`,
    bindings/trees_public_score_door.mojo `trees_r2`), through the tables
    `python/mojolearn/_native_labels_bridge.py` and `_native_trees_bridge.py`
    connect at import.
  * `accuracy_score`, `accuracy_score_weighted`: the tree adapters' accuracy
    (bindings/trees_public_mixin_score_unpack.mojo).
  * the R^2 table (core/metrics_entry_table.mojo, `publish_metrics_r2_device`):
    the x_linear fold scores (bindings/x_linear_cv_unpack.mojo `_xl_r2_entry`),
    the sequence scores (sequence/xseq_score_run.mojo), the members
    (providers/python/member_*_boundary_door.mojo) and the search RUN's
    regression scorers read it. ONE publisher per (tier, vendor) key: the
    metrics binding no longer publishes it (`core/entry_table.mojo` refuses a
    second publication with other endpoints).
  * the device-input R^2, now the R^2 table's MR_R2_SLOTS /
    MR_R2_WEIGHTED_SLOTS (metrics/r2_entry_device.mojo over
    metrics/r2_slot_device.mojo, one body with the metrics binding's
    `metric_slots` MS_R2 / MS_R2_W; lane SC wave 6: was this binding's
    by-name `metric_slots`), and `metrics_cluster_key`, the (tier, vendor)
    key the slot door resolves the resident store by
    (bindings/metrics_slot_door.mojo `_store_ready`). The k-NN, radius,
    KernelRidge and SVGP regressors'
    `score` (bindings/mcls_cluster_door.mojo `mcls_score_r2`) reads a
    resident y and prediction in place inside `resident()` (lane
    care-2-classical, 2026-12-02), as it did on the metrics binding.
  * `score_vendor`, `score_numeric_mode`: the read-back probes
    (`python/mojolearn/_backend.py` `_vendor_fn`; the score doors' mode check).

The four entries are one body with the metrics binding's
(bindings/score_entries_pack.mojo): the same kernels (metrics/score_estimator.mojo,
the five host-list bodies that left metrics/estimator.mojo for it, and
metrics/r2_entry_device.mojo), the same address contracts and `params` lists,
the same bits. None of this binding's sources imports metrics/estimator.mojo,
so an edit to another metric's kernel does not change it. The kernels launch
on the metrics binding's process DeviceContext slot
("MojolearnMetricsContext*V3", core/neural_context.mojo, named by
metrics/score_estimator.mojo as by metrics/estimator.mojo): one named slot per
process whichever binary creates it.

Compiled with the metrics binding's flags (a `darwin_metal1` member, as that
binding is). `metrics/` is CERTIFIED bit-identical Apple M4 <-> NVIDIA H100 <->
AMD MI325X at leg 11 on its 34-stage card (bindings/_mojolearn_metrics.mojo
says which card and what is owed); this file changes no kernel.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor

from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from metrics.r2_entry_device import publish_metrics_r2_device, metrics_r2_key_words
from bindings.score_entries_pack import (
    accuracy_score_binding, accuracy_score_weighted_binding, r2_score_binding, r2_score_weighted_binding,
)
from bindings.py_balanced import py_setattr
from core.neighbors_entry_table import neighbors_vendor_word
from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_gpu


# TOMBSTONE: `metric_slots` (`score_metric_slots_binding`, `_score_words`: the device-input R^2 called by name
# with Python lists) deleted 2026-12-04 by lane SC (wave 6): its one caller (bindings/mcls_cluster_door.mojo `_r2`)
# calls the R^2 table's MR_R2_SLOTS / MR_R2_WEIGHTED_SLOTS (metrics/r2_entry_device.mojo, the same `r2_slot_run`
# body); code recoverable at 4ea5aa659c.


def _publish_score_key(module: PythonObject) raises:
    # The (tier, vendor) key bindings/metrics_slot_door.mojo `_store_ready` reads to find the resident store on this
    # binary's device, as the metrics binding publishes it; a build with no GPU vendor ("none") publishes nothing and
    # its score takes the by-name entries.
    # The R^2 table's key (core/metrics_entry_table.mojo, `publish_metrics_r2_device` at module init, the same
    # vendor word): the score door's UNPACK reads it once per call (lane typed-core-L8 wave 4g). Published before
    # the no-vendor return: a build with no GPU vendor publishes (mode, -1, entry address) and its regression
    # defaults run that entry, as its by-name entries did before 4g (wave 4h).
    var r2_key = metrics_r2_key_words()
    py_setattr(module, "metrics_r2_key", Python.tuple(PythonObject(r2_key[0]), PythonObject(r2_key[1]),
                                                      PythonObject(r2_key[2])))
    var word = neighbors_vendor_word(COMPILED_VENDOR)
    if word < 0:
        return
    py_setattr(module, "metrics_cluster_key", Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(word)))


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_score.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_score() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_score")
        # R^2 for native callers in other modules (core/metrics_entry_table.mojo), published at module init as
        # the metrics binding published it; a build with no GPU vendor ("none") publishes nothing.
        publish_metrics_r2_device()
        m.def_function[entry_vendor]("score_vendor")
        m.def_function[entry_numeric_mode]("score_numeric_mode")
        m.def_function[accuracy_score_binding]("accuracy_score")
        m.def_function[accuracy_score_weighted_binding]("accuracy_score_weighted")
        m.def_function[r2_score_binding]("r2_score")
        m.def_function[r2_score_weighted_binding]("r2_score_weighted")
        var published_module = m.finalize()
        _publish_score_key(published_module)
        return image_identity_register(published_module, image_identity_gpu("score"))
    except e:
        abort(String("failed to create _mojolearn_score: ", e))
