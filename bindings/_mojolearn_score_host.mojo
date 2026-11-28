# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_score` family: the estimators' `score()`
R^2 and accuracy entries and the native R^2 table on the host column (release
family shared).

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

from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from metrics.host.metrics_oracle import METRICS_ORACLE_HOST_SABOTAGE
from metrics.host.r2_entry_host import publish_metrics_r2_host
from bindings.score_entries_host_pack import (
    accuracy_score_binding, accuracy_score_weighted_binding, r2_score_binding, r2_score_weighted_binding,
)


def score_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def score_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def score_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`, the comptime assert's witness: "cpu".
    THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD; the assert lives
    in a function body PyInit registers, so it is compiled in every build.
    `bindings/build_score_host.sh` passes -D MOJOLEARN_COLUMN_CPU."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "score host: this binding compiles the CPU column only; pass"
        " -D MOJOLEARN_COLUMN_CPU (bindings/build_score_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def score_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary was built with -D MOJOLEARN_HOST_SABOTAGE=1 (the
    gate's negative control): the perturbed value accuracy and r2 read
    (`metrics/host/metrics_oracle.mojo`, THE NEGATIVE CONTROL), the same
    flag the metrics host binding's probe answers for those oracles."""
    return PythonObject(METRICS_ORACLE_HOST_SABOTAGE)


def score_vendor_binding() raises -> PythonObject:
    """"cpu". On a CPU-only install `_backend.vendor()` is "cpu" and the
    read-back cross-check expects that string from every host binding."""
    return PythonObject(String("cpu"))


def score_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here, a host
    binding is IDENTICAL only (the build script refuses any other)."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_score_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_score_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_score_host")
        # R^2 for native callers in other modules (core/metrics_entry_table.mojo), the CPU column's table,
        # published at module init as the metrics host binding published it.
        publish_metrics_r2_host()
        module.def_function[score_host_numeric_mode_binding]("score_host_numeric_mode")
        module.def_function[score_host_vendor_binding]("score_host_vendor")
        module.def_function[score_host_column_binding]("score_host_column")
        module.def_function[score_host_sabotage_binding]("score_host_sabotage")
        module.def_function[score_vendor_binding]("score_vendor")
        module.def_function[score_numeric_mode_binding]("score_numeric_mode")
        module.def_function[accuracy_score_binding]("accuracy_score")
        module.def_function[accuracy_score_weighted_binding]("accuracy_score_weighted")
        module.def_function[r2_score_binding]("r2_score")
        module.def_function[r2_score_weighted_binding]("r2_score_weighted")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_score_host: ", error))
