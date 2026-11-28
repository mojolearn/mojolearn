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

from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from metrics.r2_entry_device import publish_metrics_r2_device
from bindings.score_entries_pack import (
    accuracy_score_binding, accuracy_score_weighted_binding, r2_score_binding, r2_score_weighted_binding,
)


def score_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER, as the `NUMERIC_*` code itself: 0 FAST, 1
    IDENTICAL; the same read-back as `metrics_numeric_mode`."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def score_vendor_binding() raises -> PythonObject:
    """THE ACCELERATOR API THIS BINARY WAS COMPILED FOR: 'metal', 'cuda',
    'hip' or 'none' (`checks/vendor.mojo`), as `metrics_vendor` answers for
    the metrics binding. `python/mojolearn/_backend.py` refuses at import
    when this disagrees with the vendor directory the set was loaded from;
    the sequence bridge reads it for the R^2 table's vendor word."""
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_score.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_score() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_score")
        # R^2 for native callers in other modules (core/metrics_entry_table.mojo), published at module init as
        # the metrics binding published it; a build with no GPU vendor ("none") publishes nothing.
        publish_metrics_r2_device()
        m.def_function[score_vendor_binding]("score_vendor")
        m.def_function[score_numeric_mode_binding]("score_numeric_mode")
        m.def_function[accuracy_score_binding]("accuracy_score")
        m.def_function[accuracy_score_weighted_binding]("accuracy_score_weighted")
        m.def_function[r2_score_binding]("r2_score")
        m.def_function[r2_score_weighted_binding]("r2_score_weighted")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_score: ", e))
