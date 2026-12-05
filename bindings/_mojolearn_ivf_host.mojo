# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_ivf` family: IVFIndex, cuVS `ivf_flat`
build plus search (lane/cpu-training-embedding-ivf, 2026-09-15; the ivf and
ivf-euclidean lanes of tools/identity_break.py).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. The arithmetic is
`ivf/host/ivf_host.mojo`, `ivf/estimator.mojo::ivf_flat_build_and_search_host`
with every device launch restated on the host (the quantizer through
`cluster/host/kmeans_oracle.mojo`); that file's header names every original.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES (`bindings/_mojolearn_ivf.mojo`):
`ivf_flat_build` and `ivf_flat_search` with the SAME address and `params`
lists, plus the read-backs `ivf_numeric_mode` (1) and `ivf_vendor` ("cpu"), so
`python/mojolearn/_ivf_impl.py` runs unchanged on a CPU-only install through
`_backend._HOST_MODULES` (`"_mojolearn_ivf": "_mojolearn_ivf_host"`). The
GPU binding exports nothing else.
"""
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_numeric_mode, entry_flag
from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_host

from core.hostptr import read_f32
from bindings.parallel_ivf_entry_host import publish_parallel_ivf_host
from bindings.py_balanced import py_setattr
from ivf.ops_entry_host_build import publish_ivf_ops_host
from bindings.ivf_host_search_door import (
    ivf_flat_index_prepare_binding,
    ivf_flat_index_release_binding,
    ivf_finalize_distances_binding,
    ivf_flat_extend_binding,
    ivf_flat_partial_search_binding,
    ivf_flat_search_binding,
)
from bindings.ivf_index_arrays_unpack import ivf_build_extents, ivf_write_index_arrays
from ivf.host.ivf_host import IVF_HOST_SABOTAGE, host_ivf_build


# The GPU binding's names, same contract.


# TOMBSTONE: ivf_flat_build_and_search (dead native entry: the retired one-call door; IVFIndex fits and searches through ivf_flat_build / ivf_flat_search) deleted 2026-10-26 by e760c256b; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_ivf.patch


def ivf_flat_build_binding(
    addrs: PythonObject, params: PythonObject
) raises -> PythonObject:
    """`ivf_flat::build` restated, the index written to the caller's five
    buffers (`bindings/ivf_index_arrays.mojo`; lane/inference-embedding-ivf-
    cholesky, 2026-09-15). Returns 0. Reference only: the shipped search
    binding carries no build."""
    var ext = ivf_build_extents(addrs, params, String("ivf_flat_build"))
    var n = ext[0]
    var dim = ext[1]
    var n_lists = ext[2]
    var x = read_f32(Int(py=addrs[0]), n * dim)
    var index = host_ivf_build(x, n, dim, n_lists, ext[3], ext[4], ext[5])
    ivf_write_index_arrays(
        addrs, index.n_rows, index.dim, index.n_lists, index.centers,
        index.center_norms, index.offsets, index.list_indices, index.list_data,
    )
    return PythonObject(0)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_ivf_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_ivf_host() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_ivf_host")
        m.def_function[entry_host_numeric_mode]("ivf_host_numeric_mode")
        m.def_function[entry_host_vendor]("ivf_host_vendor")
        m.def_function[entry_host_column]("ivf_host_column")
        m.def_function[entry_flag[IVF_HOST_SABOTAGE]]("ivf_host_sabotage")
        m.def_function[entry_host_vendor]("ivf_vendor")
        m.def_function[entry_numeric_mode]("ivf_numeric_mode")
        # TOMBSTONE: ivf_flat_build_and_search (dead native entry: the retired one-call door; IVFIndex fits and searches through ivf_flat_build / ivf_flat_search) deleted 2026-10-26 by e760c256b; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_ivf.patch
        m.def_function[ivf_flat_build_binding]("ivf_flat_build")
        m.def_function[ivf_flat_search_binding]("ivf_flat_search")
        m.def_function[ivf_flat_extend_binding]("ivf_flat_extend")
        m.def_function[ivf_flat_partial_search_binding]("ivf_flat_partial_search")
        m.def_function[ivf_finalize_distances_binding]("ivf_finalize_distances")
        m.def_function[ivf_flat_index_prepare_binding]("ivf_flat_index_prepare")
        m.def_function[ivf_flat_index_release_binding]("ivf_flat_index_release")
        var published_module = m.finalize()
        # The parallel IVF table: the distributed IVF owner calls this
        # entry natively (the doors ivf_merge_shards / ivf_shard_plan are gone).
        publish_parallel_ivf_host()
        # The IVF-Flat operations table (core/ivf_entry_table.mojo), the full
        # CPU column: the key the IVF doors read from the module.
        var ops_key = publish_ivf_ops_host()
        py_setattr(published_module, "ivf_native_key",
                   PythonObject(ops_key.mode | (ops_key.vendor << 8) | (ops_key.image << 16)))
        return image_identity_register(published_module, image_identity_host("ivf_host,ivf"))
    except e:
        abort(String("failed to create _mojolearn_ivf_host: ", e))
