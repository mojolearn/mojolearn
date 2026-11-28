# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_umap` family: UMAP on the host column
(release family decomp).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. Moved out of
`bindings/_mojolearn_metrics_host.mojo` (lane binding-split-3, 2026-11-28),
where these entries sat beside the metric functions and spectral clustering,
so a change to any of those families rebuilt and re-recorded all of them.
Every entry below is that file's, character for character (its module
docstring described them: `umap_fit_transform`, `umap_transform` and
`umap_numeric_mode` under the GPU binding's names, address contracts and
10/13 and 11/14 value `params` lists, over `umap/host/umap_oracle.mojo`: the
host k-NN, the fuzzy graph, the spectral oracle for the initialization, and
the IDENTICAL device epoch fold restated vertex by vertex);
`python/mojolearn/_umap_impl.py` runs unchanged.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES (`bindings/_mojolearn_umap.mojo`;
`umap_vendor` answering "cpu", `umap_numeric_mode`), so UMAP's owner runs
unchanged on a CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_umap": "_mojolearn_umap_host"`). The read-back probes
`umap_host_*` are the host loader's (`_backend.load_host_module`). The sabotage
probe answers for the arithmetic this binary carries (-D
MOJOLEARN_HOST_SABOTAGE=1: every UMAP negative draw keyed one epoch late).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
# `_index`: the metrics host binding's, now the leaf both import (lane binding-split-3).
from bindings.host_metrics_index_unpack import _index

from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from umap.host.umap_oracle import UMAP_ORACLE_HOST_SABOTAGE
from core.neighbors_entry_table import NeighborsEntryKey
from core.neighbors_entry_table_umap import UMAP_OP_FIT, UMAP_OP_FIT_EX, UMAP_OP_TRANSFORM, umap_ops_publish
from umap.ops_entry_host import UMAP_OPS_HOST_API, umap_ops_host_v1, umap_ops_host_words
from bindings.py_balanced import py_setattr


def umap_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def umap_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def umap_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`, the comptime assert's witness: "cpu".
    THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD; the assert lives
    in a function body PyInit registers, so it is compiled in every build.
    `bindings/build_umap_host.sh` passes -D MOJOLEARN_COLUMN_CPU."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "umap host: this binding compiles the CPU column only; pass"
        " -D MOJOLEARN_COLUMN_CPU (bindings/build_umap_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def umap_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary was built with -D MOJOLEARN_HOST_SABOTAGE=1 (the
    gate's negative control): every UMAP negative draw keyed one epoch late
    (`umap/host/umap_oracle.mojo`); the metrics host binding's probe answered
    it with the metric and spectral perturbations until lane binding-split-3."""
    return PythonObject(UMAP_ORACLE_HOST_SABOTAGE)


def umap_vendor_binding() raises -> PythonObject:
    """"cpu". On a CPU-only install `_backend.vendor()` is "cpu" and the
    read-back cross-check expects that string from every host binding."""
    return PythonObject(String("cpu"))


def umap_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here, a host
    binding is IDENTICAL only (the build script refuses any other)."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


def _want(name: String, params: PythonObject, k: Int) raises:
    """`_want`, `bindings/_mojolearn_metrics.mojo`, verbatim."""
    if len(params) != k:
        raise Error(
            name + ": params must contain " + String(k) + " values, got "
            + String(len(params))
        )


# ===========================================================================
# Group F: UMAP fit_transform and transform.
# ===========================================================================


# The UMAP exports below are UNPACK + the typed body of the UMAP operations
# table (umap/ops_entry_host.mojo `umap_ops_host_words`) + PACK. UMAP's owner
# (bindings/mani_umap_native.mojo) calls the table entry instead; the
# exports remain for the unconverted callers tools/qualify_umap_wheel.py,
# python/mojolearn/tests/test_cpu_training_umap.py and the host surface list
# python/mojolearn/host_surface.py.


def _umap_ints(params: PythonObject, positions: List[Int]) raises -> List[Int]:
    var words = List[Int](capacity=len(positions))
    for i in range(len(positions)):  # small-loop(no: the UMAP parameter words, at most 11): UNPACK
        words.append(_index(params[positions[i]]))
    return words^


def _umap_floats(params: PythonObject, positions: List[Int]) raises -> List[Float64]:
    var words = List[Float64](capacity=len(positions))
    for i in range(len(positions)):  # small-loop(no: the UMAP parameter words, at most 10): UNPACK
        words.append(Float64(py=params[positions[i]]))
    return words^


def umap_fit_transform_binding(
    x_addr: PythonObject,
    embedding_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`umap_fit_transform_binding`, `bindings/_mojolearn_metrics.mojo`, on
    the host: the same refusals in the same order, then
    `host_umap_fit_transform`. Writes the `n_samples x n_components`
    row-major embedding; returns `n_components`.

    `params` (mirrored in `_umap_impl.py`): `0 n_samples, 1 n_features,
    2 n_neighbors, 3 n_components, 4 n_epochs, 5 min_dist, 6 spread,
    7 set_op_mix_ratio, 8 local_connectivity, 9 random_state`, then
    optionally `10 learning_rate, 11 repulsion_strength,
    12 negative_sample_rate`."""
    if len(params) != 10:
        _want(String("umap_fit_transform"), params, 13)
    var int_at: List[Int] = [0, 1, 2, 3, 4, 9]
    var float_at: List[Int] = [5, 6, 7, 8]
    if len(params) == 13:
        int_at.append(12)
        float_at.append(10)
        float_at.append(11)
    var addresses: List[Int] = [_index(x_addr), _index(embedding_addr)]
    var ints = _umap_ints(params, int_at)
    var floats = _umap_floats(params, float_at)
    var columns = 0
    with GILReleased(Python()):
        columns = umap_ops_host_words(UMAP_OP_FIT, addresses, ints, floats)
    return PythonObject(columns)


def umap_fit_transform_ex_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """UMAP fit with the option-parity controls (lane/algos-decomp,
    2026-09-27). Addresses: X, embedding (out), initial embedding (0: the
    spectral initialization), supervised target (0: none). Scalars: the 13
    of `umap_fit_transform`, then 13 metric (a cuVS DistanceType, -1
    euclidean), 14 metric_arg (minkowski p), 15 a, 16 b (0, 0: fitted), 17
    target_kind (0 none, 1 categorical, 2 continuous euclidean), 18
    target_dims, 19 target_n_neighbors (0: n_neighbors), 20 target_weight."""
    _want(String("umap_fit_transform_ex addresses"), addrs, 4)
    _want(String("umap_fit_transform_ex"), params, 21)
    var int_at: List[Int] = [0, 1, 2, 3, 4, 9, 12, 13, 17, 18, 19]
    var float_at: List[Int] = [5, 6, 7, 8, 10, 11, 14, 15, 16, 20]
    var addr_at: List[Int] = [0, 1, 2, 3]
    var addresses = _umap_ints(addrs, addr_at)
    var ints = _umap_ints(params, int_at)
    var floats = _umap_floats(params, float_at)
    var columns = 0
    with GILReleased(Python()):
        columns = umap_ops_host_words(UMAP_OP_FIT_EX, addresses, ints, floats)
    return PythonObject(columns)


def umap_transform_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """`umap_transform_binding`, `bindings/_mojolearn_metrics.mojo`, on the
    host. Addresses: training X, frozen embedding, query X, output. Scalars:
    `n_train, n_queries, n_features`, then the eight legacy fit parameters
    and optionally `learning_rate, repulsion_strength,
    negative_sample_rate`. Only the output is written."""
    _want(String("umap_transform addresses"), addrs, 4)
    if len(params) != 11 and len(params) != 18:
        _want(String("umap_transform parameters"), params, 14)
    var int_at: List[Int] = [0, 1, 2, 3, 4, 5, 10]
    var float_at: List[Int] = [6, 7, 8, 9]
    if len(params) >= 14:
        int_at.append(13)
        float_at.append(11)
        float_at.append(12)
    if len(params) == 18:
        # lane/algos-decomp option parity: metric, metric_arg, a, b
        int_at.append(14)
        float_at.append(15)
        float_at.append(16)
        float_at.append(17)
    var addr_at: List[Int] = [0, 1, 2, 3]
    var addresses = _umap_ints(addrs, addr_at)
    var ints = _umap_ints(params, int_at)
    var floats = _umap_floats(params, float_at)
    var columns = 0
    with GILReleased(Python()):
        columns = umap_ops_host_words(UMAP_OP_TRANSFORM, addresses, ints, floats)
    return PythonObject(columns)


from core.manifold_member import manifold_member_publish


def _publish_umap_ops(module: PythonObject) raises:
    # The CPU column of the UMAP operations table
    # (core/neighbors_entry_table_umap.mojo): UMAP's owner
    # (bindings/mani_umap_native.mojo) calls this entry with plain values,
    # reads the key from the module attribute `umap_native_key` and compares
    # its mode with the requested one.
    var api = UMAP_OPS_HOST_API.get_or_create_ptr()
    umap_ops_publish(NeighborsEntryKey(Int(GLOBAL_NUMERIC_MODE), 0), Int(api[].entries.unsafe_ptr()),
                     umap_ops_host_v1)
    py_setattr(module, "umap_native_key", Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(0)))
    # UMAP's member entry (core/manifold_member.mojo, family 33): its fit and transform run on this table.
    manifold_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(api[].entries.unsafe_ptr()))
    # lane binding-split-3: the cluster label-pair metrics table this function also published stays
    # with the metrics host binding (bindings/_mojolearn_metrics_host.mojo `_publish_cluster_ops`).


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_umap_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_umap_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_umap_host")
        module.def_function[umap_host_numeric_mode_binding]("umap_host_numeric_mode")
        module.def_function[umap_host_vendor_binding]("umap_host_vendor")
        module.def_function[umap_host_column_binding]("umap_host_column")
        module.def_function[umap_host_sabotage_binding]("umap_host_sabotage")
        module.def_function[umap_vendor_binding]("umap_vendor")
        # The metrics host binding's registrations of these entries, in its order
        # (lane binding-split-3 moved them with their bodies).
        module.def_function[umap_fit_transform_binding]("umap_fit_transform")
        module.def_function[umap_transform_binding]("umap_transform")
        module.def_function[umap_fit_transform_ex_binding]("umap_fit_transform_ex")
        module.def_function[umap_numeric_mode_binding]("umap_numeric_mode")
        var published_module = module.finalize()
        _publish_umap_ops(published_module)
        return published_module
    except error:
        abort(String("failed to create _mojolearn_umap_host: ", error))
