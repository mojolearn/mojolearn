# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""decomposition/seam_pca_ops.mojo IN A SPLIT BUILD (lane untangle-classical, 2026-12-09; staged over it by
tools/ops/capi_split.py, overlay "decomposition/seam_pca_ops.mojo"): the same names, the PCA owned-fit entry's code
address and its publisher word asked of the decomposition unit (capi/split/unit_decomposition.mojo answers
SEAM_DECOMP_PCA_OPS_ENTRY / SEAM_DECOMP_PCA_OPS_PUBLISHER with its own compiled entry and slot). Once per Scrublet
construction that finds the table unpublished; the entry points into the decomposition unit's code, which is never
closed. Imports no PCA module."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_DECOMPOSITION
from core.seam_ids_decomp import SEAM_DECOMP_PCA_OPS_ENTRY, SEAM_DECOMP_PCA_OPS_PUBLISHER


def _pca_ops_entry(device: Int) raises -> NativeDescriptorCall:
    """The decomposition unit's PCA ops entry as a thin C function (core/split_unit.mojo `_entry_of`'s form)."""
    var addresses = List[Int]()
    var ints: List[Int] = [device]
    var word = split_unit_seam(SPLIT_UNIT_DECOMPOSITION, SEAM_DECOMP_PCA_OPS_ENTRY, addresses, ints^)
    if word == 0:
        raise Error("RuntimeError: mojolearn core: the decomposition unit has no PCA ops entry " + String(device))
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def _pca_ops_publisher(device: Int) raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [device]
    return split_unit_seam(SPLIT_UNIT_DECOMPOSITION, SEAM_DECOMP_PCA_OPS_PUBLISHER, addresses, ints^)


def decomp_pca_ops_host_entry() raises -> NativeDescriptorCall:
    return _pca_ops_entry(0)


def decomp_pca_ops_device_entry() raises -> NativeDescriptorCall:
    return _pca_ops_entry(1)


def decomp_pca_ops_host_publisher() raises -> Int:
    return _pca_ops_publisher(0)


def decomp_pca_ops_device_publisher() raises -> Int:
    return _pca_ops_publisher(1)
