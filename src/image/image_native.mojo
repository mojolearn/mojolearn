# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The image binding's typed operations table ("mojolearn.image.v1"), device image (lane image-resample,
2026-11-29). The operations, their addresses, integer words and Float64 scalars are image/image_plan.mojo's; the
public door (bindings/x_image_door.mojo) hands two List[Int] and one List[Float64] to the table with the
GIL released (the shared native descriptor transport, core/native_descriptor_abi.mojo). Typed Mojo only, no Python
import. The host image's table is image/host/image_native.mojo: the same operations, words and checks
(image/image_words.mojo)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report, native_descriptor_entry
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from image.image_plan import (
    IMAGE_NATIVE_ABI_NAME, IMG_OP_NUMERIC_MODE, IMG_OP_ZOOM, IMG_OP_MAP_COORDINATES, IMG_OP_SPLINE_FILTER,
    IMG_OP_PIL, IMG_OP_AREA, IMG_OP_LABELS, IMG_LENT_SHIFT,
)
from image.image_words import image_native_words, IMAGE_NATIVE_MAX_FLOATS
from image.resample_device import (
    image_zoom_device, image_map_coordinates_device, image_spline_filter_device, image_pil_device,
    image_area_device, image_labels_device, image_pil_reduced_device,
)


def image_native_operation(word: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """`word`: the operation, and above it which of its addresses are device memory (image/image_plan.mojo
    IMG_LENT_SHIFT; none for a caller's host arrays)."""
    var op = word & ((1 << IMG_LENT_SHIFT) - 1)
    var there = word >> IMG_LENT_SHIFT
    if op == IMG_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("image native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    image_native_words(op, a, p, f)
    if op == IMG_OP_ZOOM:
        image_zoom_device(a, p, f, there)
    elif op == IMG_OP_MAP_COORDINATES:
        image_map_coordinates_device(a, p, f, there)
    elif op == IMG_OP_SPLINE_FILTER:
        image_spline_filter_device(a, p, f, there)
    elif op == IMG_OP_PIL:
        image_pil_device(a, p, f, there)
    elif op == IMG_OP_AREA:
        image_area_device(a, p, f, there)
    elif op == IMG_OP_LABELS:
        image_labels_device(a, p, f, there)
    else:
        image_pil_reduced_device(a, p, f, there)  # IMG_OP_PIL_REDUCED, after every older operation (lane ref-gaps-2)
    return 0


def image_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # the one entry body (core/native_descriptor_call.mojo native_descriptor_entry; lane dedup-core, 2026-12-10)
    return native_descriptor_entry(image_native_operation, "image", IMAGE_NATIVE_MAX_FLOATS, op, aa, na, pp, np, ff,
                                   nf, result, context, sink)


struct ImageNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(IMAGE_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(image_native_v1)


comptime IMAGE_NATIVE_TABLE = SharedSlot[ImageNativeTable, ("MojolearnImageNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnImageNativeTableFastV1")]
