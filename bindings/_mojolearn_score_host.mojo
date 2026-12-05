# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_score` family: the estimators' `score()`
R^2 and accuracy, the native R^2 table on the host column (release family
shared). Its by-name `r2_score` / `r2_score_weighted` / `accuracy_score` /
`accuracy_score_weighted` entries went 2026-12-05 (lane SCR, wave 6): every
score calls the table (MR_R2, MR_R2_WEIGHTED, MR_ACCURACY, MR_ACCURACY_WEIGHTED).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. Moved out of
`bindings/_mojolearn_metrics_host.mojo` (lane metrics-split-1, 2026-11-28),
where these entries sat beside every metric function, so every estimator lane
on the CPU column loaded the whole metrics host binding. The entries are that
file's, character for character (bindings/score_entries_host_pack.mojo, one
body for both host bindings), over `metrics/host/metrics_oracle.mojo` and
`metrics/host/r2_entry_host.mojo`; the CPU R^2 table
(core/metrics_entry_table.mojo, `publish_metrics_r2_host`) is published here
alone, as the metrics host published it.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES (`bindings/_mojolearn_score.mojo`;
`score_vendor` answering "cpu", `score_numeric_mode`), so the score tables
connect unchanged on a CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_score": "_mojolearn_score_host"`) and beside a GPU set for a
`device="cpu"` estimator. The read-back probes `score_host_*` are the host
loader's (`_backend.load_host_module`). The sabotage probe answers for the
arithmetic this binary carries (-D MOJOLEARN_HOST_SABOTAGE=1: the perturbed
value accuracy and r2 read, `metrics/host/metrics_oracle.mojo` THE NEGATIVE
CONTROL).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_host_vendor, entry_host_column, entry_flag

from metrics.host.metrics_oracle import METRICS_ORACLE_HOST_SABOTAGE
from metrics.host.r2_entry_host import publish_metrics_r2_host
from checks.numerics import GLOBAL_NUMERIC_MODE
from bindings.py_balanced import py_setattr
# TOMBSTONE: this binding's `accuracy_score`, `accuracy_score_weighted`, `r2_score`, `r2_score_weighted` entries
# (bindings/score_entries_host_pack.mojo, called by name with boxed addresses and a params list) deleted 2026-12-05
# by lane SCR (wave 6): their callers (labels_r2, trees_r2, gbdt_adapter_score) call the CPU R^2 table's MR_R2 /
# MR_R2_WEIGHTED / MR_ACCURACY / MR_ACCURACY_WEIGHTED (metrics/host/r2_entry_host.mojo, the same functions); the
# metrics host binding keeps its own registrations of the same entries. Code recoverable at 94deea5fee.
from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_host


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_score_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_score_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_score_host")
        # R^2 for native callers in other modules (core/metrics_entry_table.mojo), the CPU column's table,
        # published at module init as the metrics host binding published it.
        publish_metrics_r2_host()
        module.def_function[entry_numeric_mode]("score_host_numeric_mode")
        module.def_function[entry_host_vendor]("score_host_vendor")
        module.def_function[entry_host_column]("score_host_column")
        module.def_function[entry_flag[METRICS_ORACLE_HOST_SABOTAGE]]("score_host_sabotage")
        module.def_function[entry_host_vendor]("score_vendor")
        module.def_function[entry_numeric_mode]("score_numeric_mode")
        var published_module = module.finalize()
        # The R^2 table's key (core/metrics_entry_table.mojo, published above at vendor 0): the score doors'
        # UNPACK reads it once per call and calls the typed entry with the GIL released (lane typed-core-L8
        # wave 4g; lane SCR wave 6 for the label and tree scores, which record it in their tables at import;
        # was the by-name `r2_score` / `r2_score_weighted` / `accuracy_score(_weighted)` entries with a params list).
        py_setattr(published_module, "metrics_r2_key",
                   Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(0)))
        return image_identity_register(published_module, image_identity_host("score_host,score"))
    except error:
        abort(String("failed to create _mojolearn_score_host: ", error))
