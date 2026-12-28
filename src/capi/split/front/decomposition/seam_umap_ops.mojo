# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""decomposition/seam_umap_ops.mojo IN A SPLIT BUILD (lane w981, 2026-12-28; staged over it by tools/ops/capi_split.py,
overlay "decomposition/seam_umap_ops.mojo"): the same names, the UMAP operations entry's code address asked of the
decomposition unit (capi/split/unit_decomposition.mojo answers SEAM_DECOMP_UMAP_OPS_ENTRY with its own compiled entry,
decomposition/umap_ops_unit.mojo). Once per function of the graph table per process (its plan); the entry points into
the decomposition unit's code, which is never closed. Imports no UMAP module."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_DECOMPOSITION
from core.seam_ids_decomp import SEAM_DECOMP_UMAP_OPS_ENTRY


def _umap_ops_entry(device: Int) raises -> NativeDescriptorCall:
    """The decomposition unit's UMAP operations entry as a thin C function (core/split_unit.mojo `_entry_of`'s form;
    capi/split/front/decomposition/seam_pca_ops.mojo `_pca_ops_entry`'s statements)."""
    var addresses = List[Int]()
    var ints: List[Int] = [device]
    var word = split_unit_seam(SPLIT_UNIT_DECOMPOSITION, SEAM_DECOMP_UMAP_OPS_ENTRY, addresses, ints^)
    if word == 0:
        raise Error("RuntimeError: mojolearn core: the decomposition unit has no UMAP operations entry "
            + String(device))
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def decomp_umap_ops_host_entry() raises -> NativeDescriptorCall:
    return _umap_ops_entry(0)


def decomp_umap_ops_device_entry() raises -> NativeDescriptorCall:
    return _umap_ops_entry(1)
