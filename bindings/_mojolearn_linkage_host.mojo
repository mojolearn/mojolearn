# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_linkage` family: the single linkage of
AgglomerativeClustering on the host column (release family cluster).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. Moved out of
`bindings/_mojolearn_solver_host.mojo` (lane binding-split-1, 2026-11-28),
where the agglomerative lane landed on 2026-09-14 beside coordinate descent:
`linkage_fit_binding` and `hierarchy_solver_native_api_v1_binding` are that
file's, character for character (its module docstring describes the fit:
`hierarchy/checks/linkage_oracle.mojo`'s stages, run since 2026-09-28 as
`hierarchy/host/linkage_host.mojo`'s Prim walk, now through
`hierarchy/linkage_fit_host_impl.mojo`).

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES (`linkage_fit`,
`hierarchy_solver_native_api_v1`, `linkage_vendor` answering "cpu",
`linkage_numeric_mode`), so the agglomerative doors run unchanged on a
CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_linkage": "_mojolearn_linkage_host"`). The read-back probes
`linkage_host_*` are the host loader's (`_backend.load_host_module`).

The sabotage arm (`-D MOJOLEARN_HOST_SABOTAGE=1`, `linkage_host_sabotage`) is
`hierarchy/host/linkage_host.mojo::LINKAGE_HOST_SABOTAGE`, the arm of the same
define the linkage code reads; the solver host binding answers the GEMM
oracle's.
"""
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
# `_index`: the solver host binding's helper, now the leaf both host bindings
# import (the body and its error text unchanged; lane binding-split-1).
from bindings.host_solver_index_unpack import _index
from hierarchy.linkage_fit_host_impl import linkage_fit_host_into
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from hierarchy.solver_descriptor_host import HIERARCHY_SOLVER_HOST_API
from hierarchy.host.linkage_host import LINKAGE_HOST_SABOTAGE
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule

from core.hostptr import i32_ptr
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE


def hierarchy_solver_native_api_v1_binding() raises -> PythonObject:
    var api = HIERARCHY_SOLVER_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def linkage_fit_binding(
    x_addr: PythonObject,
    children_addr: PythonObject,
    labels_addr: PythonObject,
    info_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Single-linkage agglomerative clustering on the host, the GPU
    binding's contract (`bindings/_mojolearn_solver.mojo::linkage_fit_binding`):
    writes `(n_rows - 1) * 2` int32 to `children_addr`, `n_rows` int32 to
    `labels_addr`, two int32 to `info_addr` (`[0]` the Boruvka round count,
    -1 HERE because the host runs Kruskal, see the module docstring; `[1]`
    `n_connected_components`, 1), and returns `info[0]`.

    `x_addr` is ROW-MAJOR `n_rows x n_cols` float32. `params` is, in this
    exact order (mirrored in `python/mojolearn/_hierarchy_impl.py`):

        0  n_rows
        1  n_cols
        2  n_clusters
        3  metric    (1 = L2SqrtExpanded, 0 = L2Expanded; every other code
                      is REFUSED BY NAME as on the device)
        4  use_knn   (0/1; 1 is REFUSED BY NAME as on the device)
    """
    if len(params) != 5:
        raise Error(
            "linkage_fit: params must contain 5 values, got "
            + String(len(params))
        )
    var x_address = _index(x_addr)
    var chp = i32_ptr(_index(children_addr))
    var lp = i32_ptr(_index(labels_addr))
    var ip = i32_ptr(_index(info_addr))
    var n_rows = _index(params[0])
    var n_cols = _index(params[1])
    var n_clusters = _index(params[2])
    var metric = _index(params[3])
    var use_knn = _index(params[4]) != 0
    with GILReleased(Python()):
        linkage_fit_host_into(x_address, chp, lp, ip, n_rows, n_cols, n_clusters, metric, use_knn)
    return PythonObject(-1)


def linkage_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def linkage_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def linkage_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`, the comptime assert's witness: "cpu".
    THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD; the assert lives
    in a function body PyInit registers, so it is compiled in every build.
    `bindings/build_linkage_host.sh` passes -D MOJOLEARN_COLUMN_CPU."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "linkage host: this binding compiles the CPU column only; pass"
        " -D MOJOLEARN_COLUMN_CPU (bindings/build_linkage_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def linkage_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary is the gate's negative control
    (-D MOJOLEARN_HOST_SABOTAGE=1): the linkage host's own arm of that define,
    `hierarchy/host/linkage_host.mojo::LINKAGE_HOST_SABOTAGE`."""
    return PythonObject(LINKAGE_HOST_SABOTAGE)


# The GPU binding's names, same contract.


def linkage_vendor_binding() raises -> PythonObject:
    """"cpu". On a CPU-only install `_backend.vendor()` is "cpu" and the
    read-back cross-check expects that string from every host binding."""
    return PythonObject(String("cpu"))


def linkage_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here, a host
    binding is IDENTICAL only (the build script refuses any other)."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_linkage_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_linkage_host() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_linkage_host")
        module.def_function[linkage_host_numeric_mode_binding]("linkage_host_numeric_mode")
        module.def_function[linkage_host_vendor_binding]("linkage_host_vendor")
        module.def_function[linkage_host_column_binding]("linkage_host_column")
        module.def_function[linkage_host_sabotage_binding]("linkage_host_sabotage")
        module.def_function[linkage_vendor_binding]("linkage_vendor")
        module.def_function[linkage_numeric_mode_binding]("linkage_numeric_mode")
        module.def_function[linkage_fit_binding]("linkage_fit")
        module.def_function[hierarchy_solver_native_api_v1_binding]("hierarchy_solver_native_api_v1")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_linkage_host: ", error))


