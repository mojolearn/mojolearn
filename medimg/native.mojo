# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The medimg binding's typed operations table ("mojolearn.medimg.v1"), device image (lane nf-medimg, 2026-12-01):
image/image_native.mojo's form. The operations, their addresses, integer words and Float64 scalars are
medimg/plan.mojo's; the public door (bindings/medimg_door.mojo) hands two List[Int] and one List[Float64] to the
table with the GIL released (core/native_descriptor_abi.mojo). Typed Mojo only, no Python import. The host image's
table is medimg/host/native.mojo: the same operations, words and checks (medimg/words.mojo)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from medimg.plan import (
    MEDIMG_NATIVE_ABI_NAME, MI_OP_NUMERIC_MODE, MI_OP_OVERLAP, MI_OP_SURFACE, MI_OP_LABEL, MI_OP_LABEL_MAX,
    MI_OP_BINCOUNT, MI_OP_LARGEST, MI_OP_FILL_HOLES, MI_OP_MORPH, MI_OP_REGISTER, MI_OP_DEMONS, MI_OP_AFFINE,
    MI_OP_WARP, MI_OP_COMPOSE, MI_OP_RATES,
)
from medimg.words import medimg_native_words, MEDIMG_NATIVE_MAX_FLOATS
from medimg.seg_device import medimg_overlap_device, medimg_surface_device, medimg_rates_device
from medimg.region_device import (
    medimg_label_device, medimg_label_max_device, medimg_bincount_device, medimg_largest_device,
    medimg_fill_holes_device, medimg_morph_device,
)
from medimg.reg_device import (
    medimg_register_device, medimg_demons_device, medimg_affine_device, medimg_warp_device, medimg_compose_device,
)


def medimg_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == MI_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("medimg native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    medimg_native_words(op, a, p, f)
    if op == MI_OP_OVERLAP:
        medimg_overlap_device(a, p, f)
    elif op == MI_OP_SURFACE:
        medimg_surface_device(a, p, f)
    elif op == MI_OP_LABEL:
        return medimg_label_device(a, p, f)
    elif op == MI_OP_LABEL_MAX:
        return medimg_label_max_device(a, p, f)
    elif op == MI_OP_BINCOUNT:
        medimg_bincount_device(a, p, f)
    elif op == MI_OP_LARGEST:
        medimg_largest_device(a, p, f)
    elif op == MI_OP_FILL_HOLES:
        medimg_fill_holes_device(a, p, f)
    elif op == MI_OP_MORPH:
        medimg_morph_device(a, p, f)
    elif op == MI_OP_REGISTER:
        medimg_register_device(a, p, f)
    elif op == MI_OP_DEMONS:
        medimg_demons_device(a, p, f)
    elif op == MI_OP_AFFINE:
        medimg_affine_device(a, p, f)
    elif op == MI_OP_WARP:
        medimg_warp_device(a, p, f)
    elif op == MI_OP_RATES:
        medimg_rates_device(a, p, f)
    else:
        medimg_compose_device(a, p, f)  # MI_OP_COMPOSE
    return 0


def medimg_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0:
            raise Error("medimg native ABI: null result")
        if nf < 0 or nf > MEDIMG_NATIVE_MAX_FLOATS or (nf > 0 and ff == 0):
            raise Error("medimg native ABI: null or invalid scalar span")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        if nf > 0:
            var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            for i in range(nf):  # small-loop(at most MEDIMG_NATIVE_MAX_FLOATS validated scalar words of one call)
                f.append(fp[i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = medimg_native_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct MedimgNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(MEDIMG_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(medimg_native_v1)


comptime MEDIMG_NATIVE_TABLE = SharedSlot[MedimgNativeTable, ("MojolearnMedimgNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnMedimgNativeTableFastV1")]
