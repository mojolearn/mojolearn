# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The image binding's typed operations table ("mojolearn.image.v1"), device image (lane image-resample,
2026-11-29). The operations, their addresses, integer words and Float64 scalars are image/image_plan.mojo's; the
public door (bindings/x_image_door.mojo) hands two List[Int] and one List[Float64] to the table with the
GIL released (the shared native descriptor transport, core/native_descriptor_abi.mojo). Typed Mojo only, no Python
import. The host image's table is image/host/image_native.mojo: the same operations, words and checks
(image/image_words.mojo)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from image.image_plan import (
    IMAGE_NATIVE_ABI_NAME, IMG_OP_NUMERIC_MODE, IMG_OP_ZOOM, IMG_OP_MAP_COORDINATES, IMG_OP_SPLINE_FILTER,
    IMG_OP_PIL, IMG_OP_AREA, IMG_OP_LABELS,
)
from image.image_words import image_native_words, IMAGE_NATIVE_MAX_FLOATS
from image.resample_device import (
    image_zoom_device, image_map_coordinates_device, image_spline_filter_device, image_pil_device,
    image_area_device, image_labels_device, image_pil_reduced_device,
)


def image_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == IMG_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("image native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    image_native_words(op, a, p, f)
    if op == IMG_OP_ZOOM:
        image_zoom_device(a, p, f)
    elif op == IMG_OP_MAP_COORDINATES:
        image_map_coordinates_device(a, p, f)
    elif op == IMG_OP_SPLINE_FILTER:
        image_spline_filter_device(a, p, f)
    elif op == IMG_OP_PIL:
        image_pil_device(a, p, f)
    elif op == IMG_OP_AREA:
        image_area_device(a, p, f)
    elif op == IMG_OP_LABELS:
        image_labels_device(a, p, f)
    else:
        image_pil_reduced_device(a, p, f)  # IMG_OP_PIL_REDUCED, after every older operation (lane ref-gaps-2)
    return 0


def image_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0:
            raise Error("image native ABI: null result")
        if nf < 0 or nf > IMAGE_NATIVE_MAX_FLOATS or (nf > 0 and ff == 0):
            raise Error("image native ABI: null or invalid scalar span")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        if nf > 0:
            var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            for i in range(nf):  # small-loop(at most IMAGE_NATIVE_MAX_FLOATS validated scalar words of one call)
                f.append(fp[i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = image_native_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct ImageNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(IMAGE_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(image_native_v1)


comptime IMAGE_NATIVE_TABLE = SharedSlot[ImageNativeTable, ("MojolearnImageNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnImageNativeTableFastV1")]
