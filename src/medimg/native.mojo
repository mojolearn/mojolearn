# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The medimg binding's typed operations table ("mojolearn.medimg.v1"), device image (lane nf-medimg, 2026-12-01):
image/image_native.mojo's form. The operations, their addresses, integer words and Float64 scalars are
medimg/plan.mojo's; the public door (bindings/medimg_door.mojo) hands two List[Int] and one List[Float64] to the
table with the GIL released (core/native_descriptor_abi.mojo). Typed Mojo only, no Python import. The host image's
table is medimg/host/native.mojo: the same operations, words and checks (medimg/words.mojo)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report, native_descriptor_entry
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from medimg.plan import (
    MEDIMG_NATIVE_ABI_NAME, MI_OP_NUMERIC_MODE, MI_OP_OVERLAP, MI_OP_SURFACE, MI_OP_LABEL, MI_OP_LABEL_MAX,
    MI_OP_BINCOUNT, MI_OP_LARGEST, MI_OP_FILL_HOLES, MI_OP_MORPH, MI_OP_REGISTER, MI_OP_DEMONS, MI_OP_AFFINE,
    MI_OP_WARP, MI_OP_COMPOSE, MI_OP_RATES, MI_OP_LABEL_ANY, MI_OP_FILL_ANY, MI_LENT_SHIFT,
)
from image.ndi_label_device import ndi_fill_device, ndi_label_device
from medimg.words import medimg_native_words, MEDIMG_NATIVE_MAX_FLOATS
from medimg.seg_device import medimg_overlap_device, medimg_surface_device, medimg_rates_device
from medimg.region_device import (
    medimg_label_device, medimg_label_max_device, medimg_bincount_device, medimg_largest_device,
    medimg_fill_holes_device, medimg_morph_device,
)
from medimg.reg_device import (
    medimg_register_device, medimg_demons_device, medimg_affine_device, medimg_warp_device, medimg_compose_device,
)


def medimg_native_operation(word: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """`word`: the operation, and above it which of its addresses are device memory (medimg/plan.mojo MI_LENT_SHIFT; none
    for a caller's host arrays; lane w912)."""
    var op = word & ((1 << MI_LENT_SHIFT) - 1)
    var there = word >> MI_LENT_SHIFT
    if op == MI_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("medimg native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    medimg_native_words(op, a, p, f)
    if op == MI_OP_OVERLAP:
        medimg_overlap_device(a, p, f, there)
    elif op == MI_OP_SURFACE:
        medimg_surface_device(a, p, f, there)
    elif op == MI_OP_LABEL:
        return medimg_label_device(a, p, f, there)
    elif op == MI_OP_LABEL_MAX:
        return medimg_label_max_device(a, p, f, there)
    elif op == MI_OP_BINCOUNT:
        medimg_bincount_device(a, p, f, there)
    elif op == MI_OP_LARGEST:
        medimg_largest_device(a, p, f, there)
    elif op == MI_OP_FILL_HOLES:
        medimg_fill_holes_device(a, p, f, there)
    elif op == MI_OP_MORPH:
        medimg_morph_device(a, p, f, there)
    elif op == MI_OP_REGISTER:
        medimg_register_device(a, p, f, there)
    elif op == MI_OP_DEMONS:
        medimg_demons_device(a, p, f, there)
    elif op == MI_OP_AFFINE:
        medimg_affine_device(a, p, f, there)
    elif op == MI_OP_WARP:
        medimg_warp_device(a, p, f, there)
    elif op == MI_OP_RATES:
        medimg_rates_device(a, p, f, there)
    elif op == MI_OP_LABEL_ANY:
        return ndi_label_device(a, p, there)
    elif op == MI_OP_FILL_ANY:
        ndi_fill_device(a, p, there)
    else:
        medimg_compose_device(a, p, f, there)  # MI_OP_COMPOSE
    return 0


def medimg_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # the one entry body (core/native_descriptor_call.mojo native_descriptor_entry; lane dedup-core, 2026-12-10)
    return native_descriptor_entry(medimg_native_operation, "medimg", MEDIMG_NATIVE_MAX_FLOATS, op, aa, na, pp, np,
                                   ff, nf, result, context, sink)


struct MedimgNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(MEDIMG_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(medimg_native_v1)


comptime MEDIMG_NATIVE_TABLE = SharedSlot[MedimgNativeTable, ("MojolearnMedimgNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnMedimgNativeTableFastV1")]
