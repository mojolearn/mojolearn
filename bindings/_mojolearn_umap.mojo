# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for UMAP (release family decomp, beside the manifold
runtime host).

These entries left `bindings/_mojolearn_metrics.mojo` for this binding (lane
binding-split-3, 2026-11-28): that binding held them beside the metric
kernels, so a change to either release family rebuilt and re-recorded both.
`umap_fit_transform`, `umap_fit_transform_ex`, `umap_transform` and
`umap_numeric_mode` are the metrics binding's, character for character, under
the same Python-visible names; `umap_vendor` is this binding's own vendor
read-back. The device column of the UMAP operations table, the module
attribute `umap_native_key` and UMAP's member entry (core/manifold_member.mojo)
are published here at init, as the metrics binding published them.

UMAP's spectral initialization (umap/spectral_init.mojo) compiles the spectral
kernels it calls into this binary; it calls no entry of the spectral binding.
The resident store (metrics/metrics_store.mojo) is shared with the spectral
binding by name and published here with the shared table's entry
(`bindings/_mojolearn_spectral.mojo` docstring, THE RESIDENT STORE).

Compiled with the metrics binding's flags (a `darwin_metal1` member, as that
binding is). Its source fixture evidence is recorded in umap/README.md; its
Python surface is gated separately by tests/test_umap_surface.py.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_enter_binding, device_plan_exit_binding, device_plan_log_binding
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder

from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.neighbors_entry_table import NeighborsEntryKey, neighbors_vendor_word
from core.neighbors_entry_table_umap import UMAP_OP_FIT, UMAP_OP_FIT_EX, UMAP_OP_TRANSFORM, umap_ops_publish
from umap.ops_entry_device import UMAP_OPS_DEVICE_API, umap_ops_device_v1, umap_ops_device_words
from bindings.py_balanced import py_setattr
from core.manifold_member import manifold_member_publish
from metrics.metrics_store import METRICS_STORE_API
from core.metrics_store_ref import metrics_store_publish


def _want(name: String, params: PythonObject, k: Int) raises:
    if len(params) != k:
        raise Error(
            name + ": params must contain " + String(k) + " values, got "
            + String(len(params))
        )

# The UMAP exports below are UNPACK + the typed body of the UMAP operations
# table (umap/ops_entry_device.mojo `umap_ops_device_words`) + PACK. UMAP's
# owner (bindings/mani_umap_native.mojo) calls the table entry instead; the
# exports remain for the unconverted callers tools/qualify_umap_wheel.py,
# tools/umap_transform_quality_check.py and the host surface list
# python/mojolearn/host_surface.py.


def _umap_ints(params: PythonObject, positions: List[Int]) raises -> List[Int]:
    var words = List[Int](capacity=len(positions))
    for i in range(len(positions)):  # small-loop(no: the UMAP parameter words, at most 11): UNPACK
        words.append(Int(py=params[positions[i]]))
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
    """Borrow input/output buffers for the supported UMAP slice.

    params order (mirrored in _umap_impl.py): n_samples, n_features,
    n_neighbors, n_components, n_epochs, min_dist, spread,
    set_op_mix_ratio, local_connectivity, random_state, then optional
    learning_rate, repulsion_strength, negative_sample_rate.
    """
    if len(params) != 10:
        _want(String("umap_fit_transform"), params, 13)
    var int_at: List[Int] = [0, 1, 2, 3, 4, 9]
    var float_at: List[Int] = [5, 6, 7, 8]
    if len(params) == 13:
        int_at.append(12)
        float_at.append(10)
        float_at.append(11)
    var addresses: List[Int] = [Int(py=x_addr), Int(py=embedding_addr)]
    var ints = _umap_ints(params, int_at)
    var floats = _umap_floats(params, float_at)
    var columns = 0
    with GILReleased(Python()):
        columns = umap_ops_device_words(UMAP_OP_FIT, addresses, ints, floats)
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
        columns = umap_ops_device_words(UMAP_OP_FIT_EX, addresses, ints, floats)
    return PythonObject(columns)


def umap_transform_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """Addresses: training X, frozen embedding, query X, output.

    Scalars: n_train, n_queries, n_features, then the eight legacy fit parameters
    and optional learning_rate, repulsion_strength, negative_sample_rate.
    The training arrays are read-only; only output is written.
    """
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
        columns = umap_ops_device_words(UMAP_OP_TRANSFORM, addresses, ints, floats)
    return PythonObject(columns)


def umap_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def _publish_umap_ops(module: PythonObject) raises:
    # The device column of the UMAP operations table
    # (core/neighbors_entry_table_umap.mojo): UMAP's owner
    # (bindings/mani_umap_native.mojo) calls this entry with plain values,
    # reads the key from the module attribute `umap_native_key` and compares
    # its mode with the requested one. A build with no GPU vendor ("none")
    # publishes nothing and records no key.
    var word = neighbors_vendor_word(COMPILED_VENDOR)
    if word < 0:
        return
    var api = UMAP_OPS_DEVICE_API.get_or_create_ptr()
    umap_ops_publish(NeighborsEntryKey(Int(GLOBAL_NUMERIC_MODE), word), Int(api[].entries.unsafe_ptr()),
                     umap_ops_device_v1)
    py_setattr(module, "umap_native_key", Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(word)))
    # UMAP's member entry (core/manifold_member.mojo, family 33): its fit and transform run on this table.
    manifold_member_publish(Int(GLOBAL_NUMERIC_MODE), word, Int(api[].entries.unsafe_ptr()))


def umap_vendor_binding() raises -> PythonObject:
    """THE ACCELERATOR API THIS BINARY WAS COMPILED FOR: 'metal', 'cuda',
    'hip' or 'none' (`checks/vendor.mojo`), as `metrics_vendor` answers for
    the metrics binding. `python/mojolearn/_backend.py` refuses at import
    when this disagrees with the vendor directory the set was loaded from."""
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_umap.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_umap() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_umap")
        m.def_function[device_plan_enter_binding]("device_plan_enter")
        m.def_function[device_plan_exit_binding]("device_plan_exit")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[umap_vendor_binding]("umap_vendor")
        # The metrics binding's registrations of these entries, in its order
        # (lane binding-split-3 moved them with their bodies).
        m.def_function[umap_fit_transform_binding]("umap_fit_transform")
        m.def_function[umap_transform_binding]("umap_transform")
        m.def_function[umap_fit_transform_ex_binding]("umap_fit_transform_ex")
        m.def_function[umap_numeric_mode_binding]("umap_numeric_mode")
        var published_module = m.finalize()
        _publish_umap_ops(published_module)
        # The image's resident store (metrics/metrics_store.mojo, lane vdf-scope-cluster4), published where the
        # SpectralClustering and UMAP members resolve it by their route's (mode, vendor)
        # (core/metrics_store_ref.mojo). A build with no GPU vendor publishes nothing. The entry is the
        # shared table's (bindings/_mojolearn_spectral.mojo docstring): the spectral binding publishes the same one.
        var store_api = METRICS_STORE_API.get_or_create_ptr()
        metrics_store_publish(Int(GLOBAL_NUMERIC_MODE), neighbors_vendor_word(COMPILED_VENDOR),
                              Int(store_api[].entries.unsafe_ptr()), store_api[].entries[0])
        return published_module
    except e:
        abort(String("failed to create _mojolearn_umap: ", e))
