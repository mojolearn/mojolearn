# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU INFERENCE binding for IVFIndex (lane/inference-embedding-ivf-cholesky,
2026-09-15): search over a saved, GPU-built index, with no build in the
binary.

HOST ONLY, IDENTICAL ONLY. It registers the GPU binding's `ivf_flat_search`,
`ivf_vendor` and `ivf_numeric_mode` names, the search from
`bindings/ivf_host_search.mojo`, the same source the internal reference
binding `bindings/_mojolearn_ivf_host.mojo` registers it from.
`ivf_flat_build` and `ivf_flat_build_and_search` are absent, so a CPU-only
install holding only this binding refuses a build by name.

Why a binding of its own: the reference binding carries the k-means
quantizer fit, and training-only code does not ship in the inference wheels.
The manifest declares this
family with `routes=None` and `serves=("_mojolearn_ivf",)`.

The sabotage arm (`ivf_search_host_sabotage`) is
`ivf/host/ivf_host.mojo::IVF_HOST_SABOTAGE`: under
`-D MOJOLEARN_HOST_SABOTAGE=1` every candidate distance walks its feature
axis descending, and every returned distance has its bits moved
(`ivf_sabotage_value_flip`), so the integer `ties` fixture moves too.
"""
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_numeric_mode, entry_flag
from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_host

from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from bindings.ivf_host_search_door import (
    ivf_flat_index_prepare_binding,
    ivf_flat_index_release_binding,
    ivf_finalize_distances_binding,
    ivf_flat_extend_binding,
    ivf_flat_partial_search_binding,
    ivf_flat_search_binding,
)
from ivf.host.ivf_host import IVF_HOST_SABOTAGE
from bindings.py_balanced import py_setattr
from ivf.ops_entry_host import publish_ivf_ops_search_host


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_ivf_search_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_ivf_search_host() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_ivf_search_host")
        module.def_function[entry_host_numeric_mode]("ivf_search_host_numeric_mode")
        module.def_function[entry_host_vendor]("ivf_search_host_vendor")
        module.def_function[entry_host_column]("ivf_search_host_column")
        module.def_function[entry_flag[IVF_HOST_SABOTAGE]]("ivf_search_host_sabotage")
        module.def_function[entry_host_vendor]("ivf_vendor")
        module.def_function[entry_numeric_mode]("ivf_numeric_mode")
        module.def_function[ivf_flat_search_binding]("ivf_flat_search")
        module.def_function[ivf_flat_extend_binding]("ivf_flat_extend")
        module.def_function[ivf_flat_partial_search_binding]("ivf_flat_partial_search")
        module.def_function[ivf_finalize_distances_binding]("ivf_finalize_distances")
        module.def_function[ivf_flat_index_prepare_binding]("ivf_flat_index_prepare")
        module.def_function[ivf_flat_index_release_binding]("ivf_flat_index_release")
        # ivf_merge_shards: no Python door (lane calltable-parallel-archive,
        # 2026-11-11); the distributed IVF owner reads the parallel IVF table
        # `_mojolearn_ivf_host` publishes.
        var published_module = module.finalize()
        # The IVF-Flat operations table (core/ivf_entry_table.mojo), the
        # search-only CPU image (no build): the key the IVF doors read.
        var ops_key = publish_ivf_ops_search_host()
        py_setattr(published_module, "ivf_native_key",
                   PythonObject(ops_key.mode | (ops_key.vendor << 8) | (ops_key.image << 16)))
        return image_identity_register(published_module, image_identity_host("ivf_search_host,ivf"))
    except error:
        abort(String("failed to create _mojolearn_ivf_search_host: ", error))
